# Non-native Slovak writers benchmark (local only)

Everything in this folder except this README and the `.gitkeep` files is **gitignored**. Real student
texts must never be committed, because the repository is public.

## How to collect texts

1. Use only texts you are allowed to use: written by non-native Slovak writers, with the author's consent.
2. Anonymise every text yourself: remove names, student IDs, e-mails, course codes and any other
   personal details.
3. Save one text per file (`.txt`, `.docx` or `.pdf`; UTF-8 for `.txt`), ideally 150 words or more:
   * `samples/non-native/human/` holds the texts written by the students
   * `samples/non-native/ai/` holds AI-written texts on comparable topics
4. To create the AI side locally (no cloud), run the helper. It writes a *new* text on the same topic
   for every human file and does not copy sentences:

   ```bash
   python research/non_native_generate.py --model Qwen/Qwen2.5-1.5B-Instruct
   # or a stronger local model (llama-cpp-python, about 5 GB download, slow on CPU):
   python research/non_native_generate.py --model gguf:bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf
   ```

   You can also add AI texts you produced yourself with any other tool, as long as you note which one.
5. Run the benchmark:

   ```bash
   python research/non_native_benchmark.py          # full detector stack
   ```

   It writes only aggregate numbers (no text) to `docs/results/non_native_results.{json,md}`:
   the false-positive rate on the human texts at thresholds 0.5 and 0.65 with bootstrap 95% CIs, the
   share of human texts in the uncertain zone, and AUROC if both folders are filled.

Aim for at least 50 human texts: with 20 texts, the 95% CI of an observed 0% FPR still reaches about 16%.
