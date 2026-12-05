"""Generate notebooks/novatel_end_to_end_colab.ipynb (end-to-end run on a Colab T4 GPU, QLoRA path)."""
import nbformat as nbf

from common import ROOT

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = [
    md("# NovaTel support assistant: end-to-end pipeline (Colab, T4 GPU)\n"
       "Reproduces the full study: B0 zero-shot, B1 few-shot and FT with **QLoRA** (4-bit NF4 base), "
       "automatic metrics, local LLM-as-a-judge and error analysis.\n\n"
       "**Before you start:** *Runtime > Change runtime type > T4 GPU*."),
    code("!git clone https://github.com/SSDS98/novatel-support-assistant.git /content/novatel\n"
         "%cd /content/novatel\n"
         "!pip -q install -r requirements.txt\n"
         "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"),
    md("## 1. Dataset\nValidates key facts, groups near-duplicates with embeddings and builds the stratified 17/3/10 split."),
    code("%cd /content/novatel/src\n!python build_dataset.py"),
    md("## 2. Baselines (same prompt, greedy decoding)"),
    code("for s in ['b0', 'b1']:\n"
         "    for st in ['test', 'robustness', 'injection']:\n"
         "        !python infer.py --system {s} --set {st} | tail -n 1"),
    md("## 3. QLoRA fine-tuning (r=8, alpha=16, q_proj/v_proj, lr 2e-4, batch 4, early stopping)"),
    code("!python train_lora.py --qlora"),
    code("import json, matplotlib.pyplot as plt\n"
         "h = json.load(open('../results/train_history.json'))\n"
         "plt.plot(h['epoch'][1:], h['train_loss'][1:], 'o-', label='train')\n"
         "plt.plot(h['epoch'], h['val_loss'], 'o-', label='validation'); plt.xlabel('epoch'); plt.ylabel('loss'); plt.legend()"),
    code("for st in ['test', 'robustness', 'injection']:\n"
         "    !python infer.py --system ft --set {st} | tail -n 1"),
    md("## 4. Automatic metrics (95% bootstrap CI, McNemar, Wilcoxon)"),
    code("!python metrics.py\nfrom IPython.display import Image, Markdown, display\n"
         "display(Markdown(open('../results/tables/summary_test.md').read()))\n"
         "display(Image('../results/figures/headline_metrics.png'))"),
    md("## 5. Local LLM-as-a-judge (Ollama + qwen2.5:7b-instruct)"),
    code("!curl -fsSL https://ollama.com/install.sh | sh\n"
         "import subprocess, time; subprocess.Popen(['ollama', 'serve']); time.sleep(5)\n"
         "!ollama pull qwen2.5:7b-instruct"),
    code("!python judge.py --rubric --pairwise | tail -n 3\n!python analysis.py\n"
         "display(Image('../results/figures/judge_rubric.png'))"),
    md("## 6. Human evaluation\n`python human_eval.py make` builds the blind rating sheet; once completed "
       "(in `human_eval/completed/`), `python human_eval.py analyze` computes judge-human agreement."),
    code("!python human_eval.py make"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"accelerator": "GPU", "colab": {"gpuType": "T4"},
                                                "kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = ROOT / "notebooks" / "novatel_end_to_end_colab.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
