#!/usr/bin/env python3
# examples/async_agents.py —— 主模型门面 + 后台子代理 + 主动汇报
#
#   python examples/async_agents.py
#
# 不需要 API key：下面的桩模型按内容返回固定结果。
#
# 展示四件事：
#   1. create_team(...) 一行装配 root engine + AgentManager；
#   2. await team.spawn(...) 立即返回，子代理在后台跑；
#   3. 子代理跑的时候，root 仍然可以 submit 新消息；
#   4. auto_report=True 让子代理完成后自动触发一次 root 汇报 turn。

import asyncio
import sys
from pathlib import Path

# When run as `python examples/async_agents.py`, the script directory is on
# sys.path instead of the repository root.  Prefer this checkout over an
# older installed aicf-core.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aicf.harness import create_team
from aicf.infra.orchestrator import ChatResponse
from aicf.infra.orchestrator.stub import StubChatClient


def respond(messages, tools):
    text = ""
    for message in reversed(messages or []):
        content = (message.get("content") if isinstance(message, dict)
                   else getattr(message, "content", ""))
        if content:
            text = str(content)
            break
    if "sub-agent has finished" in text or "<subagent_updates>" in text:
        return ChatResponse(content="子代理查完了：今天 15:00 有评审会。")
    if "检查日程" in text:
        return ChatResponse(content="今天 15:00 有评审会。")
    return ChatResponse(content="研究子代理已经派出，我还在等它。")


async def main():
    client = StubChatClient(model="stub", respond=respond)
    team = create_team(
        client=client,
        system_prompt="你是主助手。子代理完成后向用户汇报。",
        auto_report=True,
    )

    async with team:
        # 子代理在后台跑；spawn 立即返回，不阻塞 root。
        record = await team.spawn("researcher", "检查日程")
        print(f"spawned: {record.name} ({record.status})")

        # root 保持可交互：这条消息不会等子代理结束。
        team.submit("先告诉我当前进度")

        # 等 root 和子代理都安静下来（真实应用里由 UI 事件驱动，不需要轮询）。
        for _ in range(100):
            if (not team.engine.busy()
                    and all(row["status"] != "running"
                            for row in team.list_agents())):
                break
            await asyncio.sleep(0.05)

        print("agents:", team.list_agents())
        replies = [item.text for item in team.engine.items_snapshot()
                   if item.kind == "assistant" and item.text]
        print("last reply:", replies[-1] if replies else "(none)")


if __name__ == "__main__":
    asyncio.run(main())
