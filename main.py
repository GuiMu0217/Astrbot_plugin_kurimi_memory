"""栗弥记忆库 · AstrBot 插件

三层记忆，参考「主库 / 副库」的思路但把检索放在了本地：

  副库  索引.md          每条记忆一行摘要+关键词，永远整份进 prompt，几十 KB 也不怕
  主库  记忆.md 原文      只在命中话题时才把那几条原文带进 prompt
  存档  存档/YYYY-MM.md  原始对话，平时不读，`/记忆 搜索` 时才翻

检索用中文二元组 + IDF 打分，纯本地，不额外调模型。
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Optional

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star

try:
    from astrbot.api.provider import ProviderRequest
except ImportError:  # 老版本 AstrBot
    from astrbot.core.provider.entities import ProviderRequest  # type: ignore

from .kurimi import buffer as buffer_mod
from .kurimi import extract as extract_mod
from .kurimi import importer
from .kurimi import index as index_mod
from .kurimi import memory_state as mstate
from .kurimi import sync as sync_mod
from .kurimi.archive import ChatArchive
from .kurimi.store import MemoryStore


def _owner_set(raw: str) -> set[str]:
    """主人可以有多个，用逗号、空格、顿号分开都认。"""
    t = str(raw or "")
    for sep in ("，", "、", ";", "；", "|", " "):
        t = t.replace(sep, ",")
    return {x.strip() for x in t.split(",") if x.strip()}


def _first_owner(raw: str) -> str:
    """有个别地方只认一个主人（提示词里的身份说明），按填写顺序取第一个。"""
    t = str(raw or "")
    for sep in ("，", "、", ";", "；", "|", " "):
        t = t.replace(sep, ",")
    for x in t.split(","):
        if x.strip():
            return x.strip()
    return ""


PLUGIN_NAME = "astrbot_plugin_kurimi_memory"


class KurimiMemoryPlugin(Star):
    def __init__(self, context: Context, config: Any = None):
        super().__init__(context)
        self.cfg = config
        self.store: Optional[MemoryStore] = None
        self.archive: Optional[ChatArchive] = None
        self._tasks: set[asyncio.Task] = set()
        self._last_extract_at: float = 0.0
        self._last_spill_at: float = 0.0
        self._fidx: dict = {}
        self._fidx_key: Optional[tuple] = None
        self.buf = buffer_mod.SessionBuffer(10, 3)
        self._last_sync_at = 0.0
        self._last_pulse_at = 0.0
        self._extracted_keys: set[str] = set()  # 提过的对话指纹，防止同一轮提两次
        self._device = sync_mod.device_name()

    # ---------------- 配置与初始化 ----------------

    def _c(self, key: str, default: Any) -> Any:
        if self.cfg is None:
            return default
        try:
            val = self.cfg.get(key, default)
        except Exception:
            return default
        return default if val is None else val

    def _data_dir(self) -> Path:
        try:
            from astrbot.api.star import StarTools

            try:
                return Path(StarTools.get_data_dir(PLUGIN_NAME))
            except TypeError:
                return Path(StarTools.get_data_dir())
        except Exception:
            return Path(__file__).parent / "data"

    async def initialize(self) -> None:
        # 参数从配置读，模块里的常量只是出厂值——改了配置不用改代码
        mstate.L1_HITS_GATE = int(self._c("l1_hits_gate", 5))
        mstate.STABILITY_CAP = float(self._c("stability_cap", 42))
        mstate.FRESH_TAU = float(self._c("fresh_tau", 30))
        mstate.DEMOTE_THRESHOLD = float(self._c("demote_threshold", 0.12))
        mstate.BENCH_SIZE = int(self._c("max_core", 6))
        mstate.BENCH_ROTATE_HOURS = float(self._c("bench_rotate_hours", 24))
        mstate.BENCH_COOLDOWN_DAYS = float(self._c("bench_cooldown_days", 6))

        memory_dir = str(self._c("memory_dir", "")).strip()
        replica = self._data_dir() / "memory"
        seed = Path(__file__).parent / "seed"
        self.store = MemoryStore(
            memory_dir, replica, logger, seed_dir=seed if seed.exists() else None
        )
        self.archive = ChatArchive(memory_dir, replica, logger)
        state_dir = self.store.root if self.store.root else replica
        self._state = mstate.MemoryState(Path(state_dir) / mstate.STATE_FILE)
        self._state_saved_at = 0.0
        self.buf = buffer_mod.SessionBuffer(int(self._c("context_rounds", 10)), 3)
        try:
            await asyncio.to_thread(self._warmup)
        except Exception as exc:  # 网络共享慢或不可达都不该拖垮启动
            logger.warning(f"[kurimi-memory] 初始化同步失败：{exc}")

    def _warmup(self) -> None:
        assert self.store is not None
        self.store.pull(force=True)
        pending = self.store.flush_outbox()
        facts = self.store.facts(refresh=False)
        created = self._state.ensure(facts)
        demoted = self._state.demote()
        self._state.save()
        st = self.store.status()
        logger.info(
            f"[kurimi-memory] 记忆库就绪：{st['facts']} 条事实 / {st['growth']} 条成长"
            f"（{'在线' if st['online'] else '离线副本'}，待补写 {pending} 条，"
            f"新建状态 {created} 条，沉入深层 {demoted} 条）"
        )

    def _save_state_throttled(self) -> None:
        import time

        if time.time() - self._state_saved_at < 15:
            return
        self._state_saved_at = time.time()
        try:
            self._state.save()
        except Exception as exc:
            logger.debug(f"[kurimi-memory] 状态写入失败：{exc}")

    # ---------------- 容量与同步 ----------------

    async def _after_write(self) -> None:
        try:
            await asyncio.to_thread(self._enforce_capacity)
        except Exception as exc:
            logger.debug(f"[kurimi-memory] 容量整理失败：{exc}")
        try:
            await self._maybe_sync()
        except Exception as exc:
            logger.debug(f"[kurimi-memory] 同步失败：{exc}")

    def _enforce_capacity(self) -> int:
        """库太大了就淘汰最弱的，先写进遗忘档案，可回溯。"""
        if self.store is None:
            return 0
        limit = int(self._c("max_memories", 800))
        facts = self.store.facts(refresh=False)
        if len(facts) <= limit:
            return 0
        cands = []
        for e in facts:
            it = self._state.items.get(mstate.key_of(e.text, getattr(e, "who", "")))
            if not it or it.get("layer") in ("L0", "L1"):
                continue  # 身份和约定不参与淘汰
            cands.append((self._state.strength(it), e.text, getattr(e, "who", "")))
        cands.sort()
        over = len(facts) - limit
        picked = cands[:over]
        if not picked:
            return 0
        n = self.store.forget([(t, who) for _, t, who in picked], "容量淘汰")
        for _, t, who in picked:
            self._state.items.pop(mstate.key_of(t, who), None)
        self._state.save()
        logger.info(f"[kurimi-memory] 库超限 {len(facts)}/{limit}，遗忘了 {n} 条")
        return n

    def _build_sync_payload(self) -> dict:
        import time as _t

        assert self.store is not None
        facts = self.store.facts(refresh=False)
        return {
            "device": self._device,
            "ts": int(_t.time()),
            "facts": [{"at": e.at, "meta": e.meta, "text": e.text} for e in facts],
            "states": self._state.export_compact(),
        }

    def _pulse_url(self) -> str:
        url = str(self._c("sync_url", "")).strip()
        if not url:
            return ""
        if url.endswith("/push"):
            return url[: -len("/push")] + "/pulse"
        return url.rstrip("/") + "/pulse"

    async def _report_pulse(self, query: str, report: dict) -> None:
        """把「这次想起了什么」推给星图，让它放一段动画。"""
        url = self._pulse_url()
        if not url:
            return
        import time as _t

        now = _t.time()
        if now - self._last_pulse_at < 2.0:
            return
        self._last_pulse_at = now
        payload = {
            "device": self._device,
            "query": query,
            "hits": report.get("hits", []),
            "anchors": report.get("anchors", []),
            "spread": report.get("spread", []),
            "core": report.get("core", []),
        }
        ok, _ = await asyncio.to_thread(sync_mod.push, url, payload)
        if not ok:
            logger.debug("[kurimi-memory] 思考脉冲上报失败")

    async def _maybe_sync(self, force: bool = False) -> tuple[bool, str]:
        url = str(self._c("sync_url", "")).strip()
        if not url:
            return False, "未配置同步地址"
        if not url.lower().startswith(("http://", "https://")):
            return False, f"地址要以 http:// 开头，现在填的是：{url}"
        try:
            url.encode("ascii")
        except UnicodeEncodeError:
            return False, f"地址里有中文或全角字符，只能填英文和数字：{url}"
        import time as _t

        interval = float(self._c("sync_interval_sec", 120))
        if not force and _t.time() - self._last_sync_at < interval:
            return False, "还没到时间"
        self._last_sync_at = _t.time()
        payload = await asyncio.to_thread(self._build_sync_payload)
        ok, msg = await asyncio.to_thread(
            sync_mod.push, url, payload, str(self._c("sync_token", ""))
        )
        if ok:
            logger.info(f"[kurimi-memory] 已同步到 {url}")
        else:
            logger.debug(f"[kurimi-memory] 同步失败：{msg}")
        return ok, msg

    async def terminate(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        self._tasks.clear()

    # ---------------- 检索 ----------------

    @staticmethod
    def _visible_facts(facts: list, sender: str, owners: set[str]) -> list:
        """只留下「这个人能看到的记忆」。

        主人能看到没标人名的老条目 + 自己的；别人只看得到自己的，一条都不串。
        """
        sender = (sender or "").strip()
        if not sender:
            return [e for e in facts if not (getattr(e, "who", "") or "").strip()]
        if sender in owners:
            return [e for e in facts if (getattr(e, "who", "") or "").strip() in ("", sender)]
        return [e for e in facts if (getattr(e, "who", "") or "").strip() == sender]

    def _search_index(self, query: str, sender: str) -> tuple[list, list[int]]:
        """返回 (facts, 命中的下标)。索引按「人 + 内容」分别缓存，换人说话不会互相冲掉。"""
        assert self.store is not None
        owners = _owner_set(self._c("owner_qq", ""))
        facts = self._visible_facts(self.store.facts(refresh=False), sender, owners)
        slot = (sender or "").strip() or "-"
        key = (len(facts), facts[-1].line() if facts else "", tuple(sorted(owners)))
        cached = self._fidx.get(slot) if isinstance(self._fidx, dict) else None
        if cached is None or cached[0] != key:
            idx = index_mod.FactIndex(facts) if facts else None
            cached = (key, idx)
            if isinstance(self._fidx, dict):
                self._fidx[slot] = cached
        fidx = cached[1]
        hits = fidx.search(query, top_k=int(self._c("top_k", 4))) if fidx else []
        return facts, hits

    # ---------------- 注入 ----------------

    def _identity_block(self, event: AstrMessageEvent) -> str:
        """告诉模型「现在说话的是谁」。不写这段，它会默认所有人都是主人。"""
        try:
            sender = str(event.get_sender_id() or "").strip()
            name = (event.get_sender_name() or "").strip()
            gid = str(event.get_group_id() or "").strip()
        except Exception:
            return ""
        if not sender:
            return ""
        owners = _owner_set(self._c("owner_qq", ""))
        who = f"QQ {sender}" + (f"（{name}）" if name else "")
        if sender in owners:
            return f"【当前对话者】{who}，是主人本人。"
        if gid:
            return (
                f"【当前对话者】群 {gid} 里的 {who}，不是主人。"
                "按普通群友对待，别叫他主人，别提私事。"
            )
        return (
            f"【当前对话者】{who}，不是主人。"
            "按普通聊天对象对待：用「你」，不叫他主人，不主动提你们之间的事，不说私事。"
        )


    def _try_extract(self, event: AstrMessageEvent, user_text: str, bot_text: str, from_: str) -> None:
        """两个入口共用的提取闸门。

        只认「用户那句话」当指纹——同一条消息不管从哪儿触发，都只提一次。
        之前用「用户话+回复话」当指纹，两次拿到的回复不一样，就会提出两条重复记忆。
        """
        user_text = (user_text or "").strip()
        bot_text = (bot_text or "").strip()
        if len(user_text) < 8 or not bot_text:
            return
        if not bool(self._c("enable_extract", True)):
            return
        key = user_text[:80]
        if key in self._extracted_keys:
            return
        self._extracted_keys.add(key)
        if len(self._extracted_keys) > 300:
            self._extracted_keys = set(list(self._extracted_keys)[-150:])
        task = asyncio.create_task(self._extract_and_save(event, user_text, bot_text))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        logger.debug(f"[kurimi-memory] 提取（来源 {from_}）：{user_text[:30]}")

    @filter.on_llm_request()
    async def on_llm_request(self, event: AstrMessageEvent, req: ProviderRequest) -> None:
        who = self._identity_block(event)
        if who:
            req.system_prompt = (req.system_prompt or "") + "\n\n" + who

        if self.store is None or not bool(self._c("enable_inject", True)):
            return
        try:
            await asyncio.wait_for(
                asyncio.to_thread(self.store.pull, False, 30.0), timeout=5.0
            )
        except Exception:
            pass  # 拿不到远端就用副本，不阻塞回复

        try:
            in_group = bool(event.get_group_id())
        except Exception:
            in_group = False
        if in_group and not bool(self._c("inject_in_group", False)):
            return  # 群聊默认不注入私人记忆，防止串台

        try:
            try:
                sender = str(event.get_sender_id() or "").strip()
            except Exception:
                sender = ""
            facts, hits = self._search_index(event.message_str or "", sender)
            self._state.ensure(facts)
            rotated = self._state.rotate_bench(facts)
            if rotated.get("reason"):
                logger.info(
                    f"[kurimi-memory] 常规位轮换：-{rotated.get('removed')} +{rotated.get('added')}"
                )
            report: dict = {}
            digest, touched = mstate.assemble_prompt(
                facts,
                self._state,
                event.message_str or "",
                hits,
                max_anchor=int(self._c("max_anchor", 6)),
                max_core=int(self._c("max_core", 6)),
                max_hits=int(self._c("top_k", 4)),
                max_spread=int(self._c("max_spread", 3)),
                max_chars=int(self._c("max_chars", 2600)),
                report=report,
            )
            for text, who in touched:
                self._state.touch(text, who)
            self._save_state_throttled()
            if report.get("hits") or report.get("core") or report.get("anchors"):
                task = asyncio.create_task(
                    self._report_pulse(event.message_str or "", report)
                )
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
        except Exception as exc:
            logger.warning(f"[kurimi-memory] 生成记忆摘要失败：{exc}")
            return
        if digest:
            req.system_prompt = (req.system_prompt or "") + "\n\n" + digest

    # ---------------- 写 ----------------

    @filter.on_llm_response()
    async def on_llm_response(self, event: AstrMessageEvent, resp: Any) -> None:
        if self.store is None:
            return
        bot_text = (getattr(resp, "completion_text", "") or "").strip()
        user_text = (event.message_str or "").strip()
        if not bot_text:
            return

        if bool(self._c("enable_archive", True)):
            scope = str(self._c("archive_scope", "private"))
            if scope == "all" or not event.get_group_id():
                task = asyncio.create_task(
                    asyncio.to_thread(
                        self.archive.append_turn,
                        self._session_label(event),
                        user_text,
                        bot_text,
                        None,
                        self._sender_name(event),
                    )
                ) if self.archive else None
                if task:
                    self._tasks.add(task)
                    task.add_done_callback(self._tasks.discard)

        if not bool(self._c("enable_extract", True)):
            return
        if str(self._c("extract_scope", "private")) == "private" and event.get_group_id():
            return

        # 先进会话缓冲：超出轮数的那部分，等会儿一起去沉淀
        try:
            umo = event.unified_msg_origin
        except Exception:
            umo = "default"
        spill = self.buf.push(umo, user_text, bot_text)
        if spill:
            task = asyncio.create_task(self._digest_spill(event, spill))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

        if len(user_text) < 8:
            return

        cooldown = float(self._c("extract_cooldown_sec", 90))
        if time.time() - self._last_extract_at < cooldown:
            return
        self._last_extract_at = time.time()

        self._try_extract(event, user_text, bot_text, "回复钩子")

    async def _digest_spill(self, event: AstrMessageEvent, spill: list) -> None:
        """上下文里被挤出去的几轮，别白丢：判断一下有没有值得记的。"""
        if self.store is None or not spill:
            return
        # 冷却：聊得再快，也最多几分钟沉淀一次，不然每轮都调模型，钱和延迟都受不了
        cooldown = float(self._c("spill_cooldown_sec", 180))
        if time.time() - self._last_spill_at < cooldown:
            return
        self._last_spill_at = time.time()
        try:
            provider = self._provider(event)
            if provider is None:
                return
            users = "\n".join(u for u, _ in spill if u)[:1500]
            bots = "\n".join(b for _, b in spill if b)[:1500] or "……"
            if len(users) < 8:
                return
            items = await extract_mod.extract(
                provider,
                users,
                bots,
                max_items=int(self._c("spill_max_items", 2)),
                # 溢出沉淀是多轮拼起来的，还是给宽一点，不然丢上下文
                user_limit=1500,
                bot_limit=1500,
                speaker_id=str(event.get_sender_id() or "").strip(),
                speaker_name=self._sender_name(event),
                owner_id=_first_owner(self._c("owner_qq", "")),
            )
        except Exception as exc:
            logger.debug(f"[kurimi-memory] 溢出沉淀失败：{exc}")
            return
        tag = str(self._c("tag", "astrbot")).strip() or "astrbot"
        saved = 0
        for t, text, who in items:
            try:
                await self._save_fact(text, f"{tag}·{t}", who)
                saved += 1
            except Exception:
                continue
        if saved:
            logger.info(f"[kurimi-memory] 从被挤掉的 {len(spill)} 轮里沉淀了 {saved} 条")
            await self._after_write()

    def _session_label(self, event: AstrMessageEvent) -> str:
        gid = event.get_group_id()
        if gid:
            return f"群聊 {gid}"
        try:
            return f"私聊 {event.get_sender_id()}"
        except Exception:
            return "私聊"

    def _sender_name(self, event: AstrMessageEvent) -> str:
        try:
            return event.get_sender_name() or "对方"
        except Exception:
            return "对方"

    def _append_fact_sync(self, text: str, tag: str, who: str = ""):
        """（子线程跑）写一条事实，顺手把「被换掉的那条原文」带回来。"""
        self.store.last_replaced_text = None
        entry = self.store.append_fact(text, tag, who=who)
        return entry, self.store.last_replaced_text

    async def _save_fact(self, text: str, tag: str, who: str = ""):
        """统一的事实写入口。近似条目会被就地升级，状态得跟着换 key。"""
        entry, old = await asyncio.to_thread(self._append_fact_sync, text, tag, who)
        if old and old.strip() != entry.text.strip():
            k_old, k_new = mstate.key_of(old, who), mstate.key_of(entry.text, who)
            it = self._state.items.pop(k_old, None)
            if it is not None:
                it["text"] = entry.text
                it["at"] = entry.at
                it["meta"] = entry.meta
                self._state.items[k_new] = it
                self._state.save()
        # 日期类的重要事件一出现就钉住：一年只提一次的东西，等它衰没了才想起来就晚了
        if any(w in entry.text for w in mstate.PIN_WORDS):
            self._state.ensure([entry])
            it = self._state.items.get(mstate.key_of(entry.text, entry.who))
            if it and not it.get("pin"):
                it["pin"] = True
                if it.get("layer") == "L3":
                    it["layer"] = "L2"
                self._state.save()
                logger.info(f"[kurimi-memory] 自动钉住：{entry.text}")
        return entry

    async def _extract_and_save(self, event: AstrMessageEvent, user_text: str, bot_text: str) -> None:
        if self.store is None:
            return
        try:
            sender_id = str(event.get_sender_id() or "").strip()
        except Exception:
            sender_id = ""
        owner = str(self._c("owner_qq", "")).strip()
        try:
            provider = self._provider(event)
            if provider is None:
                return
            items = await extract_mod.extract(
                provider,
                user_text,
                bot_text,
                max_items=int(self._c("extract_max_items", 3)),
                user_limit=int(self._c("extract_user_chars", 600)),
                bot_limit=int(self._c("extract_bot_chars", 800)),
                speaker_id=sender_id,
                speaker_name=self._sender_name(event),
                owner_id=owner,
            )
        except Exception as exc:
            logger.debug(f"[kurimi-memory] 抽取记忆失败：{exc}")
            return
        tag_prefix = str(self._c("tag", "astrbot")).strip() or "astrbot"
        for tag, text, who in items:
            try:
                await self._save_fact(text, f"{tag_prefix}·{tag}", who or sender_id)
                logger.info(f"[kurimi-memory] 记住（{who or sender_id}）：{text}")
            except Exception as exc:
                logger.warning(f"[kurimi-memory] 写入记忆失败：{exc}")
        if items:
            await self._after_write()

    def _provider(self, event: AstrMessageEvent):
        try:
            umo = event.unified_msg_origin
        except Exception:
            umo = None
        for call in (
            lambda: self.context.get_using_provider(umo=umo),
            lambda: self.context.get_using_provider(),
        ):
            try:
                provider = call()
                if provider is not None:
                    return provider
            except Exception:
                continue
        return None

    # ---------------- 命令 ----------------

    @filter.command("导出记忆状态")
    async def cmd_export_state(self, event: AstrMessageEvent):
        """把记忆状态（谁记得牢、想起过几次）导成文本"""
        if not event.is_admin():
            yield event.plain_result("这条只给管理员用。")
            return
        text = self._state.export_compact()
        chunks = importer.chunk_text(text, 1200)
        for i, chunk in enumerate(chunks, 1):
            yield event.plain_result(f"【状态导出 {i}/{len(chunks)}】\n{chunk}")
        if len(chunks) > 1:
            yield event.plain_result(f"共 {len(chunks)} 段，顺序发到另一台设备，用 /导入记忆状态 合并。")

    @filter.command("导入记忆状态")
    async def cmd_import_state(self, event: AstrMessageEvent):
        """并入另一台设备导出的记忆状态"""
        if not event.is_admin():
            yield event.plain_result("这条只给管理员用。")
            return
        raw = event.message_str or ""
        lines = raw.splitlines()
        head = lines[0] if lines else ""
        for prefix in ("/导入记忆状态", "导入记忆状态"):
            if head.startswith(prefix):
                head = head[len(prefix):]
                break
        body = "\n".join([head] + lines[1:]).strip()
        if not body:
            yield event.plain_result("把状态内容贴在命令后面一起发。")
            return
        res = self._state.import_compact(body)
        self._state.save()
        yield event.plain_result(
            f"状态已并入：新增 {res['added']} 条，更新 {res['updated']} 条。"
        )

    @filter.command("遗忘")
    async def cmd_forget(self, event: AstrMessageEvent):
        """忘掉包含关键词的记忆：/遗忘 香菜"""
        if self.store is None:
            yield event.plain_result("记忆库还没加载好。")
            return
        if not event.is_admin():
            yield event.plain_result("这条只给管理员用。")
            return
        raw = (event.message_str or "").strip()
        for prefix in ("/遗忘", "遗忘"):
            if raw.startswith(prefix):
                raw = raw[len(prefix):].strip()
                break
        if not raw:
            yield event.plain_result("要忘什么？写成 /遗忘 关键词。")
            return
        facts = await asyncio.to_thread(self.store.facts, True)
        picked = [e for e in facts if raw in e.text]
        if not picked:
            yield event.plain_result(f"记忆里没有含「{raw}」的条目。")
            return
        victims = [(e.text, getattr(e, "who", "")) for e in picked]
        n = await asyncio.to_thread(self.store.forget, victims, "手动遗忘")
        for text, who in victims:
            self._state.items.pop(mstate.key_of(text, who), None)
        self._state.save()
        await self._after_write()
        yield event.plain_result(
            f"忘了 {n} 条，已经移进「存档/遗忘_*.md」，想找回来还能翻到。"
        )

    @filter.command("同步星图")
    async def cmd_sync_star(self, event: AstrMessageEvent):
        """立刻把记忆和状态推给电脑上的星图一次"""
        if not event.is_admin():
            yield event.plain_result("这条只给管理员用。")
            return
        url = str(self._c("sync_url", "")).strip()
        if not url:
            yield event.plain_result("还没配同步地址。插件设置里填 http://电脑IP:8765/push")
            return
        ok, msg = await self._maybe_sync(force=True)
        if ok:
            st = self.store.status() if self.store else {}
            yield event.plain_result(
                f"推过去了：{st.get('facts', 0)} 条记忆。（{url}）\n去星图右上角看看，应该变绿了。"
            )
        else:
            yield event.plain_result(f"推失败：{msg}\n检查下是不是同一个 wifi、电脑端服务有没有开。")

    @filter.command("清空遗忘")
    async def cmd_clear_forget(self, event: AstrMessageEvent):
        """彻底删掉遗忘区（不可恢复）"""
        if self.store is None:
            yield event.plain_result("记忆库还没加载好。")
            return
        if not event.is_admin():
            yield event.plain_result("这条只给管理员用。")
            return
        res = await asyncio.to_thread(self.store.clear_forget_archive)
        if res["facts"] == 0:
            yield event.plain_result("遗忘区是空的，没东西可删。")
            return
        yield event.plain_result(
            f"清空了 {res['files']} 个遗忘档案、{res['facts']} 条记录。这些彻底没了，找不回来。"
        )

    @filter.command("记忆")
    async def cmd_memory(self, event: AstrMessageEvent):
        """看记忆：/记忆 或 /记忆 搜索 关键词"""
        if self.store is None:
            yield event.plain_result("记忆库还没加载好，等我一下。")
            return
        raw = (event.message_str or "").strip()
        kw = ""
        for prefix in ("/记忆", "记忆"):
            if raw.startswith(prefix):
                kw = raw[len(prefix) :].strip()
                break

        if kw.startswith("搜索"):
            kw = kw[2:].strip()
            if not kw:
                yield event.plain_result("搜什么？写成 /记忆 搜索 关键词。")
                return
            await asyncio.to_thread(self.store.pull, True, 0)
            facts, hits = self._search_index(kw)
            lines = [f"记忆里跟「{kw}」有关的："]
            for i in hits[:5]:
                e = facts[i]
                lines.append(f"- {e.at} 〔{e.meta}〕 {e.text}")
            if self.archive and bool(self._c("enable_archive", True)):
                blocks = await asyncio.to_thread(self.archive.search, kw, 2)
                if blocks:
                    lines.append("原始对话里翻到的：")
                    lines.extend(blocks)
            if len(lines) == 1:
                lines.append("没找到。要不要我记点什么？")
            yield event.plain_result("\n".join(lines))
            return

        await asyncio.to_thread(self.store.pull, True, 0)
        facts = self.store.facts(refresh=False)
        st = self.store.status()
        lines = [
            f"记忆库：{'在线' if st['online'] else '离线副本'} · 事实 {st['facts']} 条 · 成长 {st['growth']} 条"
            + (f" · 待补写 {st['pending']} 条" if st["pending"] else "")
        ]
        for it in index_mod.build(facts)[-6:]:
            lines.append(f"- {it.at} 〔{it.meta}〕 {it.summary}")
        if self.archive and bool(self._c("enable_archive", True)):
            lines.append("想看原文就 /记忆 搜索 关键词。")
        yield event.plain_result("\n".join(lines))

    @filter.command("记住")
    async def cmd_remember(self, event: AstrMessageEvent):
        """让她记一件事：/记住 主人不吃香菜"""
        if self.store is None:
            yield event.plain_result("记忆库还没加载好。")
            return
        if not event.is_admin():
            yield event.plain_result("这条只给管理员用，别乱塞东西进来。")
            return
        raw = (event.message_str or "").strip()
        for prefix in ("/记住", "记住"):
            if raw.startswith(prefix):
                raw = raw[len(prefix) :].strip()
                break
        if not raw:
            yield event.plain_result("要记什么？写成 /记住 <一句话>。")
            return
        try:
            try:
                _who = str(event.get_sender_id() or "").strip()
            except Exception:
                _who = ""
            entry = await self._save_fact(raw, str(self._c("tag", "astrbot")) + "·手记", _who)
        except Exception as exc:
            yield event.plain_result(f"没写进去：{exc}")
            return
        action = self.store.last_fact_action
        if action == "dup":
            yield event.plain_result(f"这事我记得，不用再说一遍：{entry.text}")
        elif action == "updated":
            yield event.plain_result(f"这条我更全了：{entry.text}")
        else:
            yield event.plain_result(f"记下了：{entry.text}")

    @filter.command("记忆状态")
    async def cmd_status(self, event: AstrMessageEvent):
        """同步状态和最近一次错误"""
        if self.store is None:
            yield event.plain_result("记忆库还没加载好。")
            return
        await asyncio.to_thread(self.store.pull, True, 0)
        st = self.store.status()
        lines = [
            f"路径：{st['root'] or '（未配置）'}",
            f"状态：{'在线' if st['online'] else '离线（用本地副本）'}",
            f"事实 {st['facts']} / 成长 {st['growth']} / 待补写 {st['pending']}",
            f"检索：本地二元组索引，命中 {int(self._c('top_k', 6))} 条进 prompt",
        ]
        if st["last_error"]:
            lines.append(f"最近错误：{st['last_error']}")
        yield event.plain_result("\n".join(lines))

    @filter.command("锚定")
    async def cmd_anchor(self, event: AstrMessageEvent):
        """把一条记忆钉成身份锚（L0）：每轮固定压在最前面，不随强度漂"""
        if self.store is None:
            yield event.plain_result("记忆库还没加载好。")
            return
        if not event.is_admin():
            yield event.plain_result("这条只给管理员用。")
            return
        raw = (event.message_str or "").strip()
        for prefix in ("/锚定", "锚定"):
            if raw.startswith(prefix):
                raw = raw[len(prefix):].strip()
                break
        if not raw:
            yield event.plain_result("要锚什么？写成 /锚定 后跟要固定的身份描述")
            return
        try:
            try:
                _who = str(event.get_sender_id() or "").strip()
            except Exception:
                _who = ""
            entry = await self._save_fact(raw, "核心·锚", _who)
        except Exception as exc:
            yield event.plain_result(f"没写进去：{exc}")
            return
        facts = await asyncio.to_thread(self.store.facts, True)
        self._state.ensure(facts)
        it = self._state.items.get(mstate.key_of(entry.text, entry.who))
        if it:
            it["layer"] = "L0"
        self._state.save()
        total = sum(1 for v in self._state.items.values() if v.get("layer") == "L0")
        yield event.plain_result(
            f"锚上了：{entry.text}\n现在一共有 {total} 条身份锚，每轮都会固定压在最前面。"
        )

    @filter.command("钉住")
    async def cmd_pin(self, event: AstrMessageEvent):
        """钉住一条记忆：不衰减、不轮换、永远摆在提示词里。再发一次取消"""
        if self.store is None:
            yield event.plain_result("记忆库还没加载好。")
            return
        if not event.is_admin():
            yield event.plain_result("这条只给管理员用。")
            return
        raw = (event.message_str or "").strip()
        for prefix in ("/钉住", "钉住"):
            if raw.startswith(prefix):
                raw = raw[len(prefix):].strip()
                break
        if not raw:
            yield event.plain_result("要钉什么？写成 /钉住 3月5日是主人生日")
            return
        try:
            who = str(event.get_sender_id() or "").strip()
        except Exception:
            who = ""

        facts = await asyncio.to_thread(self.store.facts, True)
        self._state.ensure(facts)
        hit = None
        for e in facts:
            if e.text.strip() == raw or (raw in e.text and len(raw) >= 4):
                hit = e
                break

        if hit is not None:
            it = self._state.items.get(mstate.key_of(hit.text, hit.who))
            if it is None:
                self._state.ensure([hit])
                it = self._state.items.get(mstate.key_of(hit.text, hit.who))
            if it and it.get("pin"):
                it.pop("pin", None)
                self._state.save()
                yield event.plain_result(f"松开了：{hit.text}\n以后它会跟着衰减。")
                return
            if it:
                it["pin"] = True
                if it.get("layer") == "L3":
                    it["layer"] = "L2"
                self._state.save()
                yield event.plain_result(f"钉住了：{hit.text}\n这条不会衰减，也不会被轮换下去。")
                return

        try:
            entry = await self._save_fact(raw, "核心·日子", who)
        except Exception as exc:
            yield event.plain_result(f"没写进去：{exc}")
            return
        facts = await asyncio.to_thread(self.store.facts, True)
        self._state.ensure(facts)
        it = self._state.items.get(mstate.key_of(entry.text, entry.who))
        if it:
            it["pin"] = True
            it["layer"] = "L2" if it.get("layer") == "L3" else it.get("layer", "L2")
        self._state.save()
        total = sum(1 for v in self._state.items.values() if v.get("pin"))
        yield event.plain_result(
            f"钉住了：{entry.text}\n现在一共有 {total} 条钉住的记忆，它们不会随时间淡掉。"
        )

    @filter.command("同步记忆")
    async def cmd_sync(self, event: AstrMessageEvent):
        """强制和记忆库对一次账"""
        if self.store is None:
            yield event.plain_result("记忆库还没加载好。")
            return
        changed = await asyncio.to_thread(self.store.pull, True, 0)
        flushed = await asyncio.to_thread(self.store.flush_outbox)
        st = self.store.status()
        yield event.plain_result(
            f"同步完成：{'拉到更新' if changed else '没有变化'}，补写 {flushed} 条，当前 {st['facts']} 条事实。"
        )

    @filter.command("导出记忆")
    async def cmd_export(self, event: AstrMessageEvent):
        """把整份记忆导成纯文字，方便发到电脑上合并"""
        if self.store is None:
            yield event.plain_result("记忆库还没加载好。")
            return
        if not event.is_admin():
            yield event.plain_result("这条只给管理员用。")
            return
        await asyncio.to_thread(self.store.pull, True, 0)
        payload = importer.build_export(
            self.store.facts(refresh=False), self.store.growth(refresh=False)
        )
        chunks = importer.chunk_text(payload, 1200)
        for i, chunk in enumerate(chunks, 1):
            yield event.plain_result(f"【记忆导出 {i}/{len(chunks)}】\n{chunk}")
        if len(chunks) > 1:
            yield event.plain_result(
                f"一共 {len(chunks)} 条，从 1 到 {len(chunks)} 顺序发我，少一条会漏记忆。"
            )

    @filter.command("导入记忆")
    async def cmd_import(self, event: AstrMessageEvent):
        """并入一批记忆：/导入记忆 后面直接贴内容"""
        if self.store is None:
            yield event.plain_result("记忆库还没加载好。")
            return
        if not event.is_admin():
            yield event.plain_result("这条只给管理员用。")
            return
        raw = event.message_str or ""
        lines = raw.splitlines()
        head = lines[0] if lines else ""
        for prefix in ("/导入记忆", "导入记忆"):
            if head.startswith(prefix):
                head = head[len(prefix) :]
                break
        body = "\n".join([head] + lines[1:]).strip()
        if not body:
            yield event.plain_result(
                "把内容贴在命令后面一起发，比如：\n/导入记忆\n- 2026-10-27 15:00 〔dsh·偏好〕 内容"
            )
            return
        facts, growth = importer.parse_payload(body)
        if not facts and not growth:
            yield event.plain_result(
                "没认出记忆行。要的是 `- 2026-10-27 15:00 〔标签〕 内容` 这种格式。"
            )
            return
        res = await asyncio.to_thread(self.store.merge, facts, growth)
        parts = []
        if res["facts_added"] or res["facts_dup"]:
            parts.append(f"事实 +{res['facts_added']}（重复 {res['facts_dup']}）")
        if res["growth_added"] or res["growth_dup"]:
            parts.append(f"成长 +{res['growth_added']}（重复 {res['growth_dup']}）")
        yield event.plain_result("导入完成：" + "，".join(parts) + "。")

    # ---------------- 工具调用 ----------------

    @filter.llm_tool(name="kurimi_remember")
    async def tool_remember(self, event: AstrMessageEvent, text: str, tag: str = "见闻") -> str:
        """把一件值得长期记住的事写进栗弥的记忆库。

        只在出现以下情况时使用：对方说到的长期偏好、雷点、约定、称呼；
        或者两个人之间发生了一件以后还会提起的事。
        不要记录寒暄、临时情绪、一次性安排、你自己编造的内容。

        Args:
            text(string): 一句话，30 字以内，写事实。
            tag(string): 分类，取值如 偏好、约定、经历、见闻。
        """
        if self.store is None:
            return "记忆库未加载。"
        # 记住是谁说的：不传的话这条会变成「无主」，之后按人分记忆就分不出来
        try:
            who = str(event.get_sender_id() or "").strip()
        except Exception:
            who = ""
        try:
            entry = await self._save_fact(text, f"{self._c('tag', 'astrbot')}·{tag}", who)
        except Exception as exc:
            return f"记录失败：{exc}"
        action = self.store.last_fact_action
        if action == "dup":
            return f"这条已经有了，没重复写：{entry.text}"
        if action == "updated":
            return f"已记住，旧的那条合并成了：{entry.text}"
        return f"已记住：{entry.text}"
