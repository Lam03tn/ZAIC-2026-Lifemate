"""LLM agent loop: one ToolEnv per sample, schema-validated calls, greedy decoding, prompt rendered by lifemate.prompt."""
from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from datetime import datetime, timedelta

from lifemate import policy, prompt

MAX_STEPS = 8
MAX_TOKENS = 400
DEADLINE_S = 25.0
ASK_TOOL = "sys.ask_missing_info"
INTENT_RE = re.compile(r"\n\s*(?:Call|Gọi tool|Call tool|Gọi)[^\n:]{0,20}:[^\n]*")
FORMAT = "xml"
ASK_NOTE = "Đã ghi nhận câu hỏi. Nếu yêu cầu còn việc khác đã đủ thông tin mà chưa làm thì gọi tool làm ngay; nếu không thì dừng."
PLAN_RULE = ("\n0. Trước khi gọi tool, viết 1–3 câu phân tích ngắn: yêu cầu gồm những việc gì; mỗi việc dùng tool nào; tham số nào đã có "
             "trong ngữ cảnh/hội thoại/kết quả tool, tham số nào phải đọc/tìm trước; có thiếu thông tin hay ngoài phạm vi không.")
PRECHECK = ("Before calling any tool, I check point by point: (1) every task the user asked for, including its conditions (nếu/khi); "
            "(2) every value the user said for a parameter, optional ones included (a type, a room, a time, an amount), kept in Vietnamese "
            "exactly as said; (3) what must be read or searched first; (4) what is still missing and must be asked; (5) what the user did "
            "NOT ask for, which I must not do.\n(1)")

WEEKDAYS = ("Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ nhật")
FILL_OPTIONAL = ("(để trống tham số tuỳ chọn)",
                 "(tham số tuỳ chọn: người dùng đã nói rõ giá trị thì phải điền, ví dụ loại, ngày, phòng, kênh; không nói thì để trống)")

VERBATIM = ("7. Chỉ điền tham số tuỳ chọn khi người dùng nói rõ. Văn bản tự do (nội dung tin nhắn, tiêu đề...) ngắn gọn, dùng đúng lời người dùng.",
            "7. Tham số phải khớp đúng câu người dùng nói, không sửa, không thêm: (a) giá trị lấy nguyên văn từ lời người dùng, giữ nguyên cách "
            "gọi đi kèm tên (người dùng nói \"sếp Tâm\" thì dùng \"sếp Tâm\", không rút thành \"Tâm\"), không rút gọn, không diễn đạt lại, không thêm chữ, không dịch; (b) tham số tuỳ chọn "
            "CHỈ điền khi người dùng nói rõ giá trị đó, không tự thêm ghi chú, lặp lại (repeat), địa chỉ, khu vực, tiêu đề... mà người dùng không "
            "nhắc; (c) văn bản tự do (nội dung tin nhắn, ghi chú, tiêu đề) chép đúng phần người dùng muốn gửi hoặc ghi, ngắn gọn.")


SYSV2_KIND = {"read": "[đọc] ", "write": "[ghi] "}
SYSV2_KIND_NOTE = ("Cách duy nhất để hỏi lại người dùng", "Mô tả của mỗi tool mở đầu bằng [đọc] hoặc [ghi]. Cách duy nhất để hỏi lại người dùng")
SYSV2_RULE9 = ("9. Thiếu thông tin thì trước hết tự tìm bằng tool đọc của app liên quan: tool đọc không có tham số bắt buộc thì cứ gọi luôn (để trống tham số tuỳ chọn); tham số có ghi \"lấy từ <tool>\" thì gọi <tool> đó trước. Chỉ khi một tham số bắt buộc của tool GHI vẫn không suy ra được (hoặc kết quả có nhiều lựa chọn không phân biệt được): làm hết phần làm được trước, rồi gọi sys.ask_missing_info với tool_name là tool ghi đó và đúng MỘT tên tham số còn thiếu, và đó là call cuối cùng. Không bao giờ hỏi tham số của tool đọc.",
               "9. Thiếu thông tin thì trước hết tự tìm bằng tool đọc của app liên quan: tool đọc không có tham số bắt buộc thì cứ gọi luôn (tham số lọc như loại, ngày, phòng chỉ điền khi người dùng nói rõ, theo quy tắc 7); tham số có ghi \"lấy từ <tool>\" thì gọi <tool> đó trước. Chỉ khi một tham số bắt buộc vẫn không suy ra được (hoặc kết quả có nhiều lựa chọn không phân biệt được): làm hết phần làm được trước, rồi gọi sys.ask_missing_info với tool_name là tool cần tham số đó và đúng MỘT tên tham số còn thiếu, và đó là call cuối cùng. Tool đó thường là tool ghi; với tool đọc thì chỉ hỏi khi chính kết quả của nó là thứ người dùng muốn xem (tìm chuyến bay, tra tỷ giá, dò vé số, chỉ đường) mà thiếu tham số bắt buộc. Không bao giờ hỏi tham số tuỳ chọn.")
SYSV2_VERBATIM_A = ("(a) giá trị lấy nguyên văn từ lời người dùng,",
                    "(a) giá trị lấy nguyên văn từ câu người dùng thực sự nói (sau khi đã sửa lỗi nghe nhầm theo mục \"Lời người dùng\"),")
SYSV2_ASR = ("\n\nLời người dùng: là kết quả nhận dạng giọng nói tự động nên có thể nghe nhầm (từ đồng âm, sai dấu, tên riêng, mã viết tắt). "
             "Hãy hiểu theo ý hợp lý nhất với các app đang cài và ngữ cảnh; tên người/thiết bị/kênh thì đối chiếu với kết quả tool.")
SYSV2_ASR2 = (" Mỗi lượt có 2 bản nghe từ 2 hệ ASR khác nhau, mỗi bản sai ở chỗ khác: bản nào viết số, giờ, mã viết tắt (VTV3, SJC, RON95) "
              "bằng chữ số thì thường đúng các phần đó hơn; bản kia có thể đọc chúng thành chữ (vd \"rôn chín lăm\" là RON95). Kết hợp cả hai "
              "để suy ra câu người dùng thực sự nói.")
SYSV2_ASK = "Đã ghi nhận câu hỏi. Việc nào đủ thông tin mà chưa làm thì làm ngay; còn lại thì dừng, không hỏi thêm."
SYSV2_RULE2 = ("Khi đó chỉ trả lời ngắn bằng lời.", "Khi đó chỉ trả lời ngắn bằng lời, không đọc thêm gì \"cho chắc\".")

LESSONS = ("\n\nKinh nghiệm thường gặp:\n"
           "- Đọc ra ≥2 kết quả hợp lệ không phân biệt được (2 liên hệ cùng tên, 2 mục cùng điều kiện) thì KHÔNG tự chọn: làm hết phần khác trước rồi gọi sys.ask_missing_info — kể cả khi danh sách đã có sẵn trong hội thoại.\n"
           "- Việc người dùng nhắc đã được làm xong ở lượt trước, hoặc vế điều kiện \"nếu\" sai, thì KHÔNG gọi tool cho phần đó.\n"
           "- Kết quả tool đúng hơn lời trợ lý ở lượt trước; nếu mâu thuẫn thì tin kết quả tool.\n"
           "- Người dùng tự sửa giữa câu (\"à nhầm\", \"à không\", \"lộn\", \"à khoan\") thì dùng mục/giá trị ĐÃ SỬA, bỏ cái nói trước đó.\n"
           "- Thông tin cần dùng (loại vàng, số dư, ngày hết hạn, giờ, địa chỉ đích) thường nằm ở lượt trước hoặc trong kết quả một tool đọc khác — tìm ở đó trước khi định hỏi.\n"
           "- gold_price.get_price luôn kèm type: nói \"nhẫn\" → ring, \"thế giới/quốc tế\" → world, còn lại (vàng miếng, SJC, không nói rõ) → sjc.\n"
           "- Tìm danh bạ: query là đúng tên đã lưu, giữ cả chức danh đi kèm (\"Cô giáo Mai\", \"Sếp Dũng\", \"Bác Ba\"); khớp chuỗi con nên đừng cắt còn mỗi tên gọi.\n"
           "- Tool đọc danh sách/trạng thái (smart_home.get_status, các tool list_*) gọi để trống {}; đừng tự thêm lọc phòng/loại.\n"
           "- \"nhắc tôi lúc X\" (có mốc giờ) → reminders.create; \"ghi/thêm một việc\" (có hạn) → tasks.add.\n"
           "- Chủ đề/kênh ngoài enum có sẵn thì dùng tool tìm kiếm (news.search...), đừng ép vào một giá trị enum.\n"
           "- Tên gần âm xuất hiện ở nhiều app cùng lúc (cả chat lẫn email, cả cảnh báo lẫn nhắc nhở) là dấu hiệu có bẫy phân biệt: chọn nhất quán, đối chiếu kết quả tool.")
SYSV2_ROLE = ("Bạn là trợ lý giọng nói tiếng Việt. Bạn thực hiện yêu cầu MỚI NHẤT của người dùng bằng cách gọi tool (function). Bạn được chấm điểm theo các call bạn thực hiện và trạng thái cuối của app, không theo câu trả lời bằng lời.",
              """Bạn là trợ lý giọng nói tiếng Việt chạy trên thiết bị của người dùng. Bạn làm việc cho người dùng bằng cách gọi các tool trong phần "# Tools" ở trên, không phải bằng lời nói.

Bạn có gì:
- Các tool ở trên (tên dạng app.tool) là toàn bộ app đã cài trên máy và là tất cả những gì bạn làm được. Việc cần app không có trong danh sách thì coi như không làm được.
- Dữ liệu của người dùng (thiết bị, tài khoản, danh bạ, lịch, hoá đơn...) nằm trong các app. Bạn chỉ xem được bằng tool đọc (xem, liệt kê, tìm, tra giá) và chỉ thay đổi được bằng tool ghi (tạo, sửa, xoá, gửi, chuyển tiền, bật/tắt, đặt). Cách duy nhất để hỏi lại người dùng là gọi sys.ask_missing_info.
- Giờ hiện tại, múi giờ và hồ sơ người dùng nằm ở mục "Ngữ cảnh người dùng" cuối phần này; các lượt hội thoại trước nằm ngay bên dưới.

Cách làm việc:
- Việc cần làm là yêu cầu trong lượt người dùng CUỐI CÙNG (khối <tool_response> là kết quả tool, không phải lời người dùng). Việc ở các lượt trước đã xong, không làm lại. Lượt cuối có thể bổ sung, sửa hoặc huỷ một yêu cầu trước, hoặc trả lời câu bạn vừa hỏi bằng sys.ask_missing_info: khi đó làm nốt yêu cầu cũ theo ý mới, dùng thông tin của các lượt trước.
- Mỗi bước: suy nghĩ trong <think>, rồi viết <tool_call>. Hệ thống chạy các call và trả kết quả ở bước sau. Các call viết sau một tool đọc trong cùng bước sẽ bị bỏ: gọi tool đọc rồi chờ kết quả.
- Xong việc, hoặc không cần làm gì, thì trả lời một câu ngắn và không viết <tool_call>.

Cách chấm điểm (chỉ chấm các call đã chạy và trạng thái cuối của app, không chấm lời nói):
- Thiếu call cần thiết hoặc gọi thừa (kể cả tool đọc) đều bị trừ điểm.
- Tool ghi sai giá trị hoặc không được nhờ làm sai trạng thái app: cả câu 0 điểm.
- Yêu cầu không cần hoặc không thể làm bằng tool (quy tắc 2): chỉ đúng khi không gọi tool nào; gọi dù chỉ một call cũng là 0 điểm.""")


def calendar_days(now_iso: str, n: int = 8) -> dict[str, str]:
    d = datetime.fromisoformat(now_iso).date()
    return {(d + timedelta(k)).isoformat(): WEEKDAYS[(d + timedelta(k)).weekday()] + (" (hôm nay)" if k == 0 else "") for k in range(n)}

ASR_NOTE = ("\n\nLời người dùng là kết quả nhận dạng giọng nói tự động nên có thể nghe nhầm (từ đồng âm, sai dấu, tên riêng, mã viết tắt). "
            "Hãy hiểu theo ý hợp lý nhất với các app đang cài và ngữ cảnh; tên người/thiết bị/kênh thì đối chiếu với kết quả tool.")
ASR2_NOTE = (" Mỗi lượt có 2 bản nghe từ 2 hệ ASR khác nhau: bản 1 thường đúng từ tiếng Việt hơn, bản 2 thường đúng số, giờ và mã viết tắt "
             "(VTV3, SJC, RON95) hơn. Kết hợp cả hai để suy ra câu người dùng thực sự nói.")

SYSTEM = """Bạn là trợ lý giọng nói tiếng Việt. Bạn thực hiện yêu cầu MỚI NHẤT của người dùng bằng cách gọi tool (function). Bạn được chấm điểm theo các call bạn thực hiện và trạng thái cuối của app, không theo câu trả lời bằng lời.

Quy tắc:
1. Chỉ dùng các tool được cung cấp (app đã cài). Mỗi call phải đúng schema.
2. KHÔNG gọi tool nào nếu: không tool nào làm được yêu cầu; người dùng tự huỷ yêu cầu ("à thôi", "khỏi", "đừng ... nữa"); chỉ là chào hỏi/cảm ơn/tán gẫu; hoặc thông tin đã có sẵn trong hội thoại. Khi đó chỉ trả lời ngắn bằng lời.
3. Chỉ gọi tool đọc (read) khi cần id hoặc trạng thái mà ngữ cảnh/hội thoại chưa có. Không đọc trước khi tạo mới (nhắc nhở, báo thức, ghi chú, việc cần làm...). Cần người liên hệ thì tìm bằng tool tìm danh bạ.
4. Id (device_id, contact_id, event_id...) phải chép đúng từ kết quả tool hoặc hội thoại, không được tự bịa.
5. Thời gian tính theo current_time và timezone của người dùng: date-time dạng ISO 8601 có offset (vd 2026-11-16T17:00:00+07:00), date dạng YYYY-MM-DD, time dạng HH:MM.
6. Số tiền là số nguyên VND: "500 nghìn" = 500000, "năm chục nghìn" = 50000, "một trăm rưỡi" = 150000, "một triệu hai" = 1200000.
7. Chỉ điền tham số tuỳ chọn khi người dùng nói rõ. Văn bản tự do (nội dung tin nhắn, tiêu đề...) ngắn gọn, dùng đúng lời người dùng.
8. Yêu cầu có điều kiện ("nếu ... thì ..."): đọc dữ liệu cần thiết trước, chỉ hành động khi điều kiện đúng.
9. Thiếu thông tin thì trước hết tự tìm bằng tool đọc của app liên quan: tool đọc không có tham số bắt buộc thì cứ gọi luôn (để trống tham số tuỳ chọn); tham số có ghi "lấy từ <tool>" thì gọi <tool> đó trước. Chỉ khi một tham số bắt buộc của tool GHI vẫn không suy ra được (hoặc kết quả có nhiều lựa chọn không phân biệt được): làm hết phần làm được trước, rồi gọi sys.ask_missing_info với tool_name là tool ghi đó và đúng MỘT tên tham số còn thiếu, và đó là call cuối cùng. Không bao giờ hỏi tham số của tool đọc. Muốn hỏi người dùng thì chỉ được hỏi bằng cách gọi sys.ask_missing_info, không hỏi bằng lời. Tìm ra nhiều kết quả (vd 2 liên hệ cùng tên) mà người dùng không nói rõ là ai thì không được tự chọn: gọi sys.ask_missing_info.
10. Không lặp lại call đã gọi. Khi xong thì dừng gọi tool và trả lời ngắn."""


SYSTEM_EN = """You are a Vietnamese voice assistant. You carry out the user's LATEST request by calling tools (functions). You are scored on the calls you make and the final state of the apps, not on your spoken reply.

Rules:
1. Only use the tools provided (installed apps). Every call must follow its schema.
2. Call NO tool if: no tool can do the request; the user cancels the request themselves ("à thôi", "khỏi", "đừng ... nữa"); it is only a greeting/thanks/small talk; or the information is already in the conversation. Then just reply briefly.
3. Call a read tool only when you need an id or a state that the context/conversation does not have yet. Do not read before creating something new (reminders, alarms, notes, to-dos...). To find a contact, use the contact-search tool.
4. Ids (device_id, contact_id, event_id...) must be copied exactly from tool results or the conversation, never invented.
5. Times follow the user's current_time and timezone: date-time in ISO 8601 with offset (e.g. 2026-11-16T17:00:00+07:00), date as YYYY-MM-DD, time as HH:MM.
6. Money amounts are integer VND: "500 nghìn" = 500000, "năm chục nghìn" = 50000, "một trăm rưỡi" = 150000, "một triệu hai" = 1200000.
7. Fill optional parameters only when the user says them explicitly. Free text (message content, titles...) is short and uses the user's own words.
8. Conditional requests ("nếu ... thì ..."): read the needed data first, act only if the condition holds.
9. If information is missing, first look it up with a read tool of the relevant app: a read tool with no required parameter can be called right away (leave optional parameters empty); for a parameter whose description says "lấy từ <tool>", call that <tool> first. Only when a required parameter of a WRITE tool still cannot be inferred (or the results contain several options that cannot be told apart): do everything you can first, then call sys.ask_missing_info with tool_name = that write tool and exactly ONE missing parameter name, as the very last call. Never ask for a parameter of a read tool. Ask the user only by calling sys.ask_missing_info, never in words. If a search returns several matches (e.g. 2 contacts with the same name) and the user did not say which one, do not pick one yourself: call sys.ask_missing_info.
10. Do not repeat a call you already made. When done, stop calling tools and reply briefly.
11. Language: you may think in English, but every argument value that comes from the user (message text, titles, notes, labels, search queries, names, places) must stay in Vietnamese exactly as the user said it. Never translate argument values."""

TEXTS = {  # only our own prompt text changes; the catalog and the user's words stay Vietnamese
    "vi": {"system": SYSTEM, "rules": "Quy tắc:", "plan": PLAN_RULE, "asr": ASR_NOTE, "asr2": ASR2_NOTE, "ask": ASK_NOTE,
           "ask_again": "đã hỏi lại người dùng rồi, không hỏi thêm", "ctx": "Ngữ cảnh người dùng: ", "hyp": "Bản nghe {}: {}"},
    "en": {"system": SYSTEM_EN, "rules": "Rules:",
           "plan": ("\n0. Before calling tools, write 1–3 short sentences of analysis: which tasks the request contains; which tool each task "
                    "uses; which parameters are already in the context/conversation/tool results and which must be read/searched first; "
                    "whether information is missing or the request is out of scope."),
           "asr": ("\n\nThe user's text is automatic speech recognition output, so it may contain mishearings (homophones, wrong diacritics, "
                   "proper names, acronyms). Interpret it in the way that makes most sense given the installed apps and the context; check "
                   "names of people/devices/channels against tool results."),
           "asr2": (" Each turn has 2 hypotheses from 2 different ASR systems: hypothesis 1 is usually better on Vietnamese words, hypothesis 2 "
                    "is usually better on numbers, times and acronyms (VTV3, SJC, RON95). Combine both to work out what the user actually said."),
           "ask": ("Question recorded. If the request still has other tasks that have enough information and are not done yet, call those "
                   "tools now; otherwise stop."),
           "ask_again": "already asked the user, do not ask again", "ctx": "User context: ", "hyp": "Hypothesis {}: {}"},
}

def until_repeat(text: str) -> str:
    """Text up to (excluding) the first non-empty line that already appeared."""
    seen, keep = set(), []
    for line in text.splitlines():
        key = line.strip()
        if key and key in seen:
            break
        seen.add(key)
        keep.append(line)
    return "\n".join(keep).rstrip()


def history_messages(history: list[dict], user_texts: list[str]) -> list[dict]:
    """user_texts[k] = transcript of the k-th user turn in history."""
    msgs, k = [], 0
    for turn in history:
        if turn["role"] == "user":
            msgs.append({"role": "user", "content": user_texts[k]})
            k += 1
            continue
        calls = turn.get("tool_calls") or []
        results = turn.get("tool_results") or [{}] * len(calls)
        for c, r in zip(calls, results):  # one call -> its result per step, the same rhythm the agent loop runs in
            msgs += [{"role": "assistant", "content": "", "calls": [c]}, {"role": "tool", "content": json.dumps(r, ensure_ascii=False)}]
        msgs.append({"role": "assistant", "content": turn.get("text") or ""})
    return msgs


def build_context(item: dict, catalog_tools: dict, final_text: str, history_texts: list[str], plan: bool = False,
                  examples: str = "", note: str = "", lang: str = "vi", weekday: bool = False,
                  fill_optional: bool = False, verbatim: bool = False, sysv2: str = "", lessons: bool = False) -> tuple[str, list[dict], list[dict]]:
    """-> (system prompt, tool specs shown to the model, messages up to the current user turn)."""
    ctx = {k: v for k, v in item["context"].items() if k != "installed_apps"}
    if weekday:
        ctx["thứ trong tuần"] = calendar_days(ctx["current_time"])
    t = TEXTS[lang]
    rules = t["system"].replace(*FILL_OPTIONAL) if fill_optional else t["system"]
    assert not fill_optional or rules != t["system"], "--fill-optional: rule 9 text not found (vi only)"
    if verbatim:
        assert VERBATIM[0] in rules, "--verbatim: rule 7 text not found (vi only)"
        rules = rules.replace(*VERBATIM)
    if sysv2:
        swaps = [SYSV2_RULE9] + ([SYSV2_VERBATIM_A] if verbatim else []) + ([SYSV2_ROLE, SYSV2_RULE2] if sysv2 in "bc" else []) + (
            [SYSV2_KIND_NOTE] if sysv2 == "c" else [])
        for old, new in swaps:
            assert old in rules, f"--sysv2: text not found (vi only): {old[:40]}"
            rules = rules.replace(old, new)
        note = note.replace(ASR_NOTE, SYSV2_ASR).replace(ASR2_NOTE, SYSV2_ASR2)
    rules = rules.replace(t["rules"], t["rules"] + t["plan"]) if plan else rules
    rules = rules + LESSONS if lessons else rules
    system = (rules + (examples + note if sysv2 else note + examples)  # sysv2: examples next to the rules, the ASR note next to the context
              + "\n\n" + t["ctx"] + json.dumps(ctx, ensure_ascii=False))
    names = dict.fromkeys([t for a in item["context"]["installed_apps"].values() for t in a["tools"]] + [ASK_TOOL])
    tools = [catalog_tools[n] for n in names if n in catalog_tools]
    if sysv2 == "c":
        tools = [{**t, "description": SYSV2_KIND.get(t.get("kind"), "") + t["description"]} for t in tools]
    return system, tools, history_messages(item["history"], history_texts) + [{"role": "user", "content": final_text}]


def run_sample(item: dict, env, catalog_tools: dict, final_text: str, history_texts: list[str],
               complete: Callable[..., dict], model: str, fmt: str = FORMAT, prefill: str = "", plan: bool = False,
               examples: str = "", drop: dict[str, set[str]] | None = None, deadline_s: float = DEADLINE_S, note: str = "",
               max_tokens: int = MAX_TOKENS, keep_prose: bool = False, close_think: bool = False,
               keep_think: bool = False, lang: str = "vi", precheck: str = "", weekday: bool = False,
               fill_optional: bool = False, no_repeat: bool = False, verbatim: bool = False, sysv2: str = "",
               replay: list[dict] | None = None, gold_type: bool = False, lessons: bool = False,
               repass: Callable[[list[dict]], str | None] | None = None) -> dict:
    t0 = time.time()
    replay = replay or []
    system, tools, msgs = build_context(item, catalog_tools, final_text, history_texts, plan, examples, note, lang, weekday, fill_optional,
                                        verbatim, sysv2, lessons)
    specs = {t["name"]: t for t in tools}
    log, asked, reads = [], False, {}
    ui, repassed = len(msgs) - 1, None  # index of the current user turn; its new text once re-heard
    for step in range(MAX_STEPS):
        if time.time() - t0 > deadline_s:
            break
        if step < len(replay):
            out, calls = {"text": replay[step]["text"], "finish_reason": replay[step]["finish"], "usage": replay[step].get("usage")}, replay[step]["calls"]
        else:
            pre = prefill + (precheck if step == 0 else "")
            out = complete(prompt.render(system, tools, msgs, fmt, pre), model, max_tokens=max_tokens, ctx=(system, tools, msgs, fmt, pre))
            out["text"] = pre + out["text"]
            _, calls = prompt.parse(out["text"], fmt, specs)
            intent = INTENT_RE.search(out["text"]) if not calls else None
            if intent and not any(n in intent.group(0) for n in specs):
                intent = None
            if not calls and (out.get("finish_reason") == "length" or intent):
                # greedy repetition loop, or a call written as plain text ("Call: tool.x ..."): keep the plan, force a <tool_call>
                head = (out["text"][: intent.start()] if intent else until_repeat(out["text"])).rstrip() + "\n<tool_call>\n"
                out2 = complete(prompt.render(system, tools, msgs, fmt, head), model, max_tokens=max_tokens, ctx=(system, tools, msgs, fmt, head))
                out = {**out2, "text": head + out2["text"]}
                _, calls = prompt.parse(out["text"], fmt, specs)
            if close_think and not calls and fmt == "q35think" and "</think>" not in out["text"] and out.get("finish_reason") == "stop":
                head = out["text"].rstrip() + "\n</think>\n\n"
                out2 = complete(prompt.render(system, tools, msgs, fmt, head), model, max_tokens=max_tokens, ctx=(system, tools, msgs, fmt, head))
                out = {**out2, "text": head + out2["text"]}
                _, calls = prompt.parse(out["text"], fmt, specs)
        log.append({"text": out["text"], "n_calls": len(calls), "finish": out.get("finish_reason"), "usage": out.get("usage")} | ({"replay": True} if step < len(replay) else {}))
        if not calls:
            break
        parsed = [policy.prune(c, drop or {}) for c in calls if not isinstance(c, str)]  # malformed blocks are dropped
        parsed = [policy.fill_gold_type(c, final_text) for c in parsed] if gold_type else parsed
        if not parsed:
            break
        results, executed = [], []
        for c in parsed:
            if c["name"] == ASK_TOOL and asked:
                results.append({"ok": False, "error": TEXTS[lang]["ask_again"]})  # one ask per sample: never send a second
                executed.append(c)
                continue
            key = json.dumps(c, sort_keys=True, ensure_ascii=False)
            if no_repeat and key in reads:  # an identical read is answered with its first result, env not called
                results.append(reads[key])
                executed.append(c)
                break
            v = env.validate(c["name"], c["arguments"])  # schema check only: a rejected call is never sent
            res = env.call(c["name"], c["arguments"]) if v["ok"] else {"ok": False, "error": v["error"]}
            if c["name"] == ASK_TOOL and v["ok"]:
                asked = True  # let the model still do the parts that need no missing info
                res = {**res, "note": SYSV2_ASK if sysv2 else TEXTS[lang]["ask"]}
            results.append(res)
            executed.append(c)
            if v["ok"] and catalog_tools.get(c["name"], {}).get("kind") == "read":
                reads[key] = res
                break  # later calls of this turn were planned without this read's result: let the model re-plan
        # context = only what really ran
        prose = out["text"].split("<tool_call>")[0].split("</think>")[-1].strip() if keep_prose else ""
        # the reasoning of earlier steps is kept, as in the Qwen3.5 template
        think = (out["text"].split("</think>")[0] if "</think>" in out["text"] else out["text"].split("<tool_call>")[0]) if keep_think else ""
        msgs.append({"role": "assistant", "content": prose, "calls": executed, "reasoning": think})
        msgs += [{"role": "tool", "content": json.dumps(r, ensure_ascii=False)} for r in results]
        if step < len(replay) and (executed, results) != (replay[step]["calls"], replay[step]["results"]):
            raise RuntimeError(f"takeover replay diverged at step {step}")
        log[-1] |= {"calls": executed, "results": results}  # what really ran this step
        if repass and repassed is None and reads:  # once, after the first read: re-hear the turn with the names it returned
            repassed = repass([r for c, r in zip(executed, results) if catalog_tools.get(c["name"], {}).get("kind") == "read"]) or ""
            if repassed:
                msgs[ui] = {"role": "user", "content": repassed}
    return {"id": item["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash(),
            "_steps": log, "_sec": round(time.time() - t0, 2)} | ({"_repass": repassed} if repass else {})

