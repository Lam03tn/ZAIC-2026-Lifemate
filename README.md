# LifeMate

```text
Audio ──┬── PhoWhisper-large ──> bản nghe 1 ──┐
        └── Gipformer RNN-T ───> bản nghe 2 ──┴──> Qwen3.5-4B <──> tool ──> tool_calls + state_hash
```

1. **Nghe:** mọi lượt nói của người dùng đi qua hai ASR, ra hai bản nghe. PhoWhisper được gợi ý trước từ vựng của mẫu: tên trong hồ sơ, tên ứng dụng, giá trị trong schema tool.
2. **Prompt:** LLM nhận quy tắc, ngữ cảnh người dùng, schema tool và cả hai bản nghe.
3. **Gọi tool:** mỗi bước, LLM suy nghĩ ngắn rồi gọi tool. Call được kiểm tra schema, chạy trên `ToolEnv`, kết quả trả lại cho LLM.
4. **Nghe lại:** sau lần đọc dữ liệu đầu tiên, PhoWhisper nghe lại câu cuối với các tên vừa tìm được. Nếu khác thì thay bản nghe 1.
5. **Dừng:** khi LLM không gọi thêm tool hoặc hết 8 bước. Thiếu thông tin bắt buộc thì gọi `sys.ask_missing_info`, ngoài phạm vi thì không gọi tool nào.

| File | Việc |
|---|---|
| `predict.py`, `predict_notebook.ipynb` | Chạy toàn bộ luồng trên |
| `vocab.py` | Từ vựng gợi ý cho PhoWhisper |
| `gip_worker.py`, `gip/` | Gipformer (icefall) |
| `lifemate/` | Prompt và vòng lặp agent |
| `models/` | Cấu hình ba model; link tải trọng số trong các file `*.WEIGHT.txt` |
