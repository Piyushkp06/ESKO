import json
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, Field

from packguard.chat.tools import ChatToolContext, execute_tool
from packguard.llm.prompts import CHAT_SYSTEM_PROMPT
from packguard.llm.provider import LLMProvider


ToolName = Literal[
    "get_finding",
    "get_rule",
    "search_rulebook",
    "get_element",
    "what_if_scale",
]


class ToolInvocation(BaseModel):
    name: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)


class AgentPlan(BaseModel):
    tool_calls: list[ToolInvocation] = Field(default_factory=list)
    refusal: bool = False
    missing_document: str | None = None


class AgentAnswer(BaseModel):
    answer: str
    cited_finding_ids: list[str] = Field(default_factory=list)
    cited_rule_ids: list[str] = Field(default_factory=list)
    cited_element_ids: list[str] = Field(default_factory=list)


class AgentTurn(BaseModel):
    question: str
    answer: str
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tool_outputs: list[dict[str, Any]] = Field(default_factory=list)
    cited_finding_ids: list[str] = Field(default_factory=list)
    cited_rule_ids: list[str] = Field(default_factory=list)
    cited_element_ids: list[str] = Field(default_factory=list)
    refused: bool = False


def prepare_finding_question(finding_id: str) -> str:
    return f"Explain finding {finding_id}, including its rule and evidence."


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "dict"):
        return value.dict()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _question_key(question: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", question.lower()).strip("_")
    return (key[:64] or "question").rstrip("_")


def _missing_document(question: str) -> str | None:
    if re.search(r"\b(gst|tax rate|tax rates)\b", question, re.IGNORECASE):
        return "an official source document for the requested tax rate"
    if re.search(r"\b(legal|legality|lawful|compliant|compliance)\b", question, re.IGNORECASE):
        return "the applicable jurisdiction's official regulations and qualified legal review"
    return None


def _clause_turn(
    question: str,
    context: ChatToolContext,
) -> AgentTurn | None:
    if not re.search(r"\bclause\b", question, re.IGNORECASE):
        return None
    explicit_finding = re.search(r"\bF-\d+\b", question, re.IGNORECASE)
    finding_id = context.focus_finding_id or (
        explicit_finding.group(0) if explicit_finding else None
    )
    if not finding_id:
        return _refusal(
            question,
            "a selected finding in report.json so its source clause can be identified",
        )
    try:
        finding = execute_tool("get_finding", {"finding_id": finding_id}, context)
    except (KeyError, LookupError, TypeError, ValueError):
        return _refusal(
            question,
            f"the requested finding {finding_id} in report.json",
        )
    rule_id = str(finding["rule_id"])
    try:
        rule = execute_tool("get_rule", {"rule_id": rule_id}, context)
    except (KeyError, LookupError, TypeError, ValueError):
        return _refusal(
            question,
            f"the source rule {rule_id} in the selected rulebook",
        )
    source = rule["source"]
    clause = source.get("clause")
    clause_label = f", clause {clause}" if clause else ""
    answer = (
        f"Finding {finding_id} cites rule {rule_id}{clause_label}: "
        f'"{source["quote"]}".'
    )
    finding_ids, rule_ids = [str(finding["id"])], [rule_id]
    answer = _ensure_citations(answer, finding_ids, rule_ids, [])
    outputs = [
        {"name": "get_finding", "arguments": {"finding_id": finding_id}, "result": finding},
        {"name": "get_rule", "arguments": {"rule_id": rule_id}, "result": rule},
    ]
    return AgentTurn(
        question=question,
        answer=answer,
        tool_calls=[
            {"name": item["name"], "arguments": item["arguments"]}
            for item in outputs
        ],
        tool_outputs=outputs,
        cited_finding_ids=finding_ids,
        cited_rule_ids=rule_ids,
    )


def _refusal(question: str, missing_document: str) -> AgentTurn:
    answer = (
        "I cannot answer this from the PackGuard context. The missing document is "
        f"{missing_document}. I can answer questions grounded in the uploaded artwork, "
        "product specification, selected rulebook, and report. I do not provide legal "
        "advice; regulatory interpretation must be confirmed by the regulatory team."
    )
    return AgentTurn(question=question, answer=answer, refused=True)


def _context_manifest(context: ChatToolContext) -> dict[str, Any]:
    findings = context.report.get("findings", [])
    if not isinstance(findings, list):
        findings = []
    rules = getattr(context.rulebook, "rules", [])
    return {
        "finding_ids": [
            str(item.get("id"))
            for item in findings
            if isinstance(item, dict) and item.get("id") is not None
        ],
        "rule_ids": [
            str(getattr(rule, "id", rule.get("id") if isinstance(rule, dict) else ""))
            for rule in rules
        ],
        "has_artwork": context.artwork is not None,
        "has_spec": context.spec is not None,
        "has_rulebook": context.rulebook is not None,
        "focused_finding_id": context.focus_finding_id,
    }


def _extract_ids(tool_outputs: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    finding_ids: list[str] = []
    rule_ids: list[str] = []
    for call in tool_outputs:
        result = call.get("result")
        if call.get("name") == "search_rulebook" and isinstance(result, list):
            rule_ids.extend(
                str(item["id"])
                for item in result
                if isinstance(item, dict) and item.get("id")
            )
            continue
        if not isinstance(result, dict):
            continue
        if result.get("id") and (
            call.get("name") == "get_finding" or "rule_id" in result
        ):
            finding_ids.append(str(result["id"]))
        if result.get("rule_id"):
            rule_ids.append(str(result["rule_id"]))
        if call.get("name") == "get_rule" and result.get("id"):
            rule_ids.append(str(result["id"]))
        for item in result.get("results", []):
            if isinstance(item, dict) and item.get("id"):
                rule_ids.append(str(item["id"]))
        checks = result.get("flips", []) + result.get("checks_evaluated", [])
        for item in checks:
            if isinstance(item, dict):
                if item.get("finding_id"):
                    finding_ids.append(str(item["finding_id"]))
                if item.get("rule_id"):
                    rule_ids.append(str(item["rule_id"]))
    return list(dict.fromkeys(finding_ids)), list(dict.fromkeys(rule_ids))


def _number_tokens(text: str) -> set[Decimal]:
    values: set[Decimal] = set()
    for token in re.findall(
        r"(?<![A-Za-z0-9])[-+]?\d+(?:\.\d+)?%?(?![A-Za-z0-9])", text
    ):
        try:
            values.add(Decimal(token.rstrip("%")).normalize())
        except InvalidOperation:
            continue
    return values


def _format_measurement(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _what_if_fallback(tool_outputs: list[dict[str, Any]]) -> str:
    for call in tool_outputs:
        result = call.get("result")
        if call.get("name") != "what_if_scale" or not isinstance(result, dict):
            continue
        panel = result.get("panel", call.get("arguments", {}).get("panel", "panel"))
        pct = result.get("change_pct", call.get("arguments", {}).get("pct", 0))
        flips = result.get("flips", [])
        if not flips:
            return f"No checks flipped for {panel} at {_format_measurement(pct)}% scale change."
        descriptions = []
        for item in flips:
            if not isinstance(item, dict):
                continue
            values = item.get("values", [])
            if values:
                details = ", ".join(
                    f"{_format_measurement(value.get('old_mm'))} mm to "
                    f"{_format_measurement(value.get('new_mm'))} mm"
                    for value in values
                    if isinstance(value, dict)
                )
            else:
                details = (
                    f"{_format_measurement(item.get('old_value'))} to "
                    f"{_format_measurement(item.get('new_value'))}"
                )
            descriptions.append(
                f"{item.get('rule_id', item.get('check_id', 'check'))}: {details}"
            )
        return (
            f"For {panel} at {_format_measurement(pct)}% scale change, "
            + "; ".join(descriptions)
            + "."
        )
    return "The what-if tool returned no scale result."


def _ensure_citations(
    answer: str,
    finding_ids: list[str],
    rule_ids: list[str],
    element_ids: list[str],
) -> str:
    missing = [
        item
        for item in finding_ids + rule_ids + element_ids
        if item.casefold() not in answer.casefold()
    ]
    if missing:
        answer = f"{answer.rstrip()} Sources: {', '.join(missing)}."
    if "legal advice" not in answer.casefold():
        answer = (
            f"{answer.rstrip()} This is not legal advice; regulatory interpretation "
            "must be confirmed by the regulatory team."
        )
    return answer


def run_agent_turn(
    question: str,
    context: ChatToolContext,
    provider: LLMProvider,
    history: list[dict[str, str]] | None = None,
) -> AgentTurn:
    question = question.strip()
    if not question:
        raise ValueError("A chat question is required.")

    missing_document = _missing_document(question)
    if missing_document:
        return _refusal(question, missing_document)
    clause_turn = _clause_turn(question, context)
    if clause_turn is not None:
        return clause_turn

    key = _question_key(question)
    manifest = _context_manifest(context)
    planner_prompt = (
        f"{CHAT_SYSTEM_PROMPT}\n\n"
        "Select only the tools needed to answer the user's question. Use get_finding and "
        "get_rule for findings, and always call what_if_scale for scale hypotheticals. "
        "If the answer is outside the available context, set refusal=true and name the "
        "missing document. Available tool names: get_finding, get_rule, search_rulebook, "
        "get_element, what_if_scale.\n\n"
        f"Context manifest:\n{json.dumps(manifest, sort_keys=True)}\n"
        f"Recent conversation:\n{json.dumps(history or [], ensure_ascii=True)}\n"
        f"User question:\n{question}"
    )
    plan = provider.generate_json(
        planner_prompt,
        AgentPlan,
        cache_key=f"chat_{key}_plan",
    )
    if plan.refusal:
        return _refusal(
            question,
            plan.missing_document or "a document containing the requested information",
        )

    tool_outputs: list[dict[str, Any]] = []
    for invocation in plan.tool_calls:
        arguments = _jsonable(invocation.arguments)
        try:
            result = execute_tool(invocation.name, arguments, context)
        except (KeyError, LookupError, TypeError, ValueError) as error:
            result = {"error": str(error)}
        tool_outputs.append(
            {"name": invocation.name, "arguments": arguments, "result": _jsonable(result)}
        )

    explicit_finding = re.search(r"\bF-\d+\b", question, re.IGNORECASE)
    finding_ids, rule_ids = _extract_ids(tool_outputs)
    element_ids = [
        str(call["result"]["id"])
        for call in tool_outputs
        if call.get("name") == "get_element"
        and isinstance(call.get("result"), dict)
        and call["result"].get("id")
    ]
    if explicit_finding and not finding_ids:
        return _refusal(
            question,
            f"the requested finding {explicit_finding.group(0)} in report.json",
        )

    if not finding_ids:
        focused_id = context.focus_finding_id
        if focused_id:
            try:
                result = execute_tool("get_finding", {"finding_id": focused_id}, context)
            except (KeyError, LookupError, TypeError, ValueError):
                result = None
            if isinstance(result, dict) and result.get("id"):
                tool_outputs.append(
                    {
                        "name": "get_finding",
                        "arguments": {"finding_id": focused_id},
                        "result": _jsonable(result),
                    }
                )
                finding_ids, rule_ids = _extract_ids(tool_outputs)

    for rule_id in rule_ids[:]:
        try:
            result = execute_tool("get_rule", {"rule_id": rule_id}, context)
        except (KeyError, LookupError, TypeError, ValueError):
            continue
        tool_outputs.append(
            {
                "name": "get_rule",
                "arguments": {"rule_id": rule_id},
                "result": _jsonable(result),
            }
        )

    finding_ids, extracted_rule_ids = _extract_ids(tool_outputs)
    rule_ids = list(dict.fromkeys(rule_ids + extracted_rule_ids))
    if not finding_ids and not rule_ids and not element_ids:
        return _refusal(
            question,
            "a report finding or selected rulebook entry relevant to the question",
        )

    answer_prompt = (
        f"{CHAT_SYSTEM_PROMPT}\n\n"
        "Answer using only these tool outputs. Do not invent details. Cite the applicable "
        "finding id and rule id where available; cite element ids when an extracted element "
        "is the only source. For a what-if answer, use only measurements returned by "
        "what_if_scale.\n\n"
        f"Question:\n{question}\n"
        f"Conversation:\n{json.dumps(history or [], ensure_ascii=True)}\n"
        f"Tool outputs:\n{json.dumps(tool_outputs, sort_keys=True, ensure_ascii=True)}"
    )
    answer_result = provider.generate_json(
        answer_prompt,
        AgentAnswer,
        cache_key=f"chat_{key}_answer",
    )

    has_what_if = any(call["name"] == "what_if_scale" for call in tool_outputs)
    answer_text = answer_result.answer.strip()
    if has_what_if:
        allowed_numbers = _number_tokens(
            json.dumps(tool_outputs, sort_keys=True, ensure_ascii=True)
        )
        if not _number_tokens(answer_text).issubset(allowed_numbers):
            answer_text = _what_if_fallback(tool_outputs)

    cited_findings = list(dict.fromkeys(finding_ids + answer_result.cited_finding_ids))
    cited_rules = list(dict.fromkeys(rule_ids + answer_result.cited_rule_ids))
    cited_elements = list(
        dict.fromkeys(element_ids + answer_result.cited_element_ids)
    )
    answer_text = _ensure_citations(
        answer_text, finding_ids, rule_ids, element_ids
    )
    return AgentTurn(
        question=question,
        answer=answer_text,
        tool_calls=[
            {"name": call["name"], "arguments": call["arguments"]}
            for call in tool_outputs
        ],
        tool_outputs=tool_outputs,
        cited_finding_ids=cited_findings,
        cited_rule_ids=cited_rules,
        cited_element_ids=cited_elements,
    )
