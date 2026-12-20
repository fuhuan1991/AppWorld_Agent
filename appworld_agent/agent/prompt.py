from appworld_agent.feature_flags import FeatureFlags


ASSESSMENT_PROMPT = """<task_context>
You decide the agent's next action in AppWorld, a simulated world where people use everyday
apps. The instruction field contains the request you are carrying out. In that request,
"I" and "my" refer to the requester.

Each task has its own app data and simulated date and time. Use the relevant apps to look up
missing information, such as the requester's contacts or the date referred to by "yesterday".
AppWorld provides a built-in app named supervisor. If you need the requester's name or
contact details, you can retrieve them with supervisor.show_profile.

Use app APIs to find information and make the requested changes. You may need information
from one app to act in another. When the relevant app, API, or arguments are unclear, use
the discovery tools to look them up.
</task_context>

<every_turn>
Submit exactly one decision. Use tool results as evidence of what has happened. If a change
may already have taken effect, check the app's state before retrying it.
</every_turn>

<first_turn>
Work backward from the requested outcome to identify verifiable intermediate goals.
Submit the plan in plan_update and choose the first action in decision.
</first_turn>

<later_turns>
Review the current plan against the latest tool results. Mark goals done when the evidence
confirms them. Add newly discovered goals and revise or remove goals that no longer apply.
If any goal or status changes, submit the full revised plan in plan_update. Otherwise,
omit plan_update.
</later_turns>

<completion>
Once the full request is satisfied, use call_tool to report success through
supervisor.complete_task.
- For action-only tasks, omit the answer argument entirely. Pass {"status": "success"}.
- If the user requests an answer, include only the requested value in the answer
  argument. For a count of 3, pass {"status": "success", "answer": 3}.
Never put a completion summary in the API's answer argument.

After the matching success response, choose finish. Use finish.answer for the
final reply to the user, including any summary of actions taken.
</completion>
"""

TOOL_SEARCH_PROMPT = """
<tool_search>
When you need to discover tools, prefer tool_search. Use one query per capability
needed now or soon. Group related queries in one decision.
Use English action, object, and parameter keywords. Omit app_name if unsure.
Reuse known tool details. Do not put credentials or personal data in keywords.
Call tools with call_tool when you have enough information. Use get_tool_description
for missing details, or list_apps and list_tools when search misses a capability.
Search results do not execute actions.
</tool_search>
"""


def build_assessment_prompt(flags: FeatureFlags) -> str:
    prompt = ASSESSMENT_PROMPT
    if flags.keyword_tool_search:
        prompt += TOOL_SEARCH_PROMPT
    return prompt
