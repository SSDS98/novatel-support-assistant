"""Generate notebooks/Proj3_NovaTel_Colab.ipynb (end-to-end run on a Colab T4, QLoRA path)."""
import nbformat as nbf

from common import ROOT

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = [
    md("# Proj3 — Triagem e resposta no apoio ao cliente NovaTel (Colab, GPU T4)\n"
       "Reproduz o estudo de caso completo: B0 zero-shot, B1 few-shot e FT com **QLoRA** (base a 4 bits NF4, "
       "como descrito no Projeto 2), métricas automáticas, LLM-as-a-judge local e análise.\n\n"
       "**Antes de começar:** *Runtime → Change runtime type → T4 GPU*. Faça upload de `proj3.zip` "
       "(pasta `proj3` sem `.venv` nem `results`)."),
    code("from google.colab import files\n"
         "up = files.upload()            # escolher proj3.zip\n"
         "!unzip -q -o proj3.zip -d /content && ls /content/proj3"),
    code("%cd /content/proj3\n"
         "!pip -q install -r requirements.txt\n"
         "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"),
    md("## 1. Dataset\nValida os factos-chave, agrupa quase-duplicados por embeddings e faz a divisão estratificada 17/3/10."),
    code("%cd /content/proj3/src\n!python build_dataset.py"),
    md("## 2. Baselines (mesmo prompt, descodificação greedy)"),
    code("for s in ['b0', 'b1']:\n"
         "    for st in ['test', 'robustez', 'injecao']:\n"
         "        !python infer.py --system {s} --set {st} | tail -n 1"),
    md("## 3. Fine-tuning QLoRA (r=8, α=16, q_proj/v_proj, lr 2e-4, batch 4, early stopping)"),
    code("!python train_lora.py --qlora"),
    code("import json, matplotlib.pyplot as plt\n"
         "h = json.load(open('../results/train_history.json'))\n"
         "plt.plot(h['epoch'][1:], h['train_loss'][1:], 'o-', label='treino')\n"
         "plt.plot(h['epoch'], h['val_loss'], 'o-', label='validação'); plt.xlabel('época'); plt.ylabel('loss'); plt.legend()"),
    code("for st in ['test', 'robustez', 'injecao']:\n"
         "    !python infer.py --system ft --set {st} | tail -n 1"),
    md("## 4. Métricas automáticas (IC 95% bootstrap, McNemar, Wilcoxon)"),
    code("!python metrics.py\nfrom IPython.display import Image, Markdown, display\n"
         "display(Markdown(open('../results/tables/summary_test.md').read()))\n"
         "display(Image('../results/figures/headline_metrics.png'))"),
    md("## 5. LLM-as-a-judge local (Ollama + qwen2.5:7b-instruct)"),
    code("!curl -fsSL https://ollama.com/install.sh | sh\n"
         "import subprocess, time; subprocess.Popen(['ollama', 'serve']); time.sleep(5)\n"
         "!ollama pull qwen2.5:7b-instruct"),
    code("!python judge.py --rubric --pairwise | tail -n 3\n!python analysis.py\n"
         "display(Image('../results/figures/judge_rubric.png'))"),
    md("## 6. Avaliação humana\n`python human_eval.py make` gera a folha cega; depois de preenchida "
       "(em `human_eval/preenchidas/`), `python human_eval.py analyze` calcula a concordância juiz–humanos."),
    code("!python human_eval.py make"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"accelerator": "GPU", "colab": {"gpuType": "T4"},
                                                "kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = ROOT / "notebooks" / "Proj3_NovaTel_Colab.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
