import os
from typing import TypedDict
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

# --- 1. 配置 ---
if not os.environ.get("ZHIPUAI_API_KEY"):
    print("错误: 请先在终端设置环境变量 ZHIPUAI_API_KEY")
    exit()

ICP_RULES = "1.行业：智能锁/安全门/家居。2.规模：20人+。3.地域：中东/中亚/欧洲。4.需有展厅。"

# --- 2. 定义 Agent 状态 ---
class AgentState(TypedDict):
    lead_info: str
    decision: str
    reply_draft: str # 新增：存储生成的信函草稿

# --- 3. 定义节点逻辑 ---
# 智谱 API 已全面兼容 OpenAI 格式，官方推荐直接使用 ChatOpenAI
llm = ChatOpenAI(
    model="glm-4.7", 
    openai_api_key=os.environ.get("ZHIPUAI_API_KEY"),
    openai_api_base="https://api.z.ai/api/coding/paas/v4/"
)

def judge_node(state: AgentState):
    """节点1：判定线索"""
    print(f"-> [Node: Judger] 正在判定线索...")
    prompt = f"线索：{state['lead_info']}\n规则：{ICP_RULES}\n请输出结论 [ACCEPT] 或 [REJECT] 及理由。"
    response = llm.invoke(prompt)
    return {"decision": response.content}

def welcome_email_node(state: AgentState):
    """节点2：生成欢迎信"""
    print(f"-> [Node: Emailer] 检测到 ACCEPT，正在生成英文欢迎信...")
    prompt = f"针对该线索生成一封专业的英文入驻欢迎信：{state['lead_info']}"
    response = llm.invoke(prompt)
    return {"reply_draft": response.content}

def regret_letter_node(state: AgentState):
    """节点3：生成拒绝函"""
    print(f"-> [Node: Regret] 检测到 REJECT，正在生成中文拒绝函...")
    prompt = f"针对该线索生成一封礼貌的中文拒绝函，解释目前暂不匹配：{state['lead_info']}"
    response = llm.invoke(prompt)
    return {"reply_draft": response.content}

# --- 4. 逻辑分支函数 ---
def check_decision(state: AgentState):
    """判断下一步该走哪个节点"""
    if "[ACCEPT]" in state["decision"].upper():
        return "accepted"
    return "rejected"

# --- 5. 构建状态机 ---
workflow = StateGraph(AgentState)

# 添加三个功能节点
workflow.add_node("judger", judge_node)
workflow.add_node("welcome", welcome_email_node)
workflow.add_node("regret", regret_letter_node)

# 设置流程连线
workflow.set_entry_point("judger")

# 【核心：条件分支】
workflow.add_conditional_edges(
    "judger",           # 从 judger 节点出来后
    check_decision,     # 根据这个函数的返回值决定去向
    {
        "accepted": "welcome", # 如果返回 accepted，去 welcome 节点
        "rejected": "regret"   # 如果返回 rejected，去 regret 节点
    }
)

# 无论发信还是发拒绝函，最后都结束
workflow.add_edge("welcome", END)
workflow.add_edge("regret", END)

app = workflow.compile()

# --- 6. 运行测试 ---
if __name__ == "__main__":
    # 测试一个不合格的线索（比如个人代理）
    test_lead = "一个来自越南的个人，没有任何团队和展厅，想在朋友圈卖门。"
    
    print(f"输入线索: {test_lead}\n")
    final_state = app.invoke({"lead_info": test_lead})
    
    print("\n--- 最终决策 ---")
    print(final_state["decision"])
    print("\n--- 生成的信函草稿 ---")
    print(final_state["reply_draft"])
