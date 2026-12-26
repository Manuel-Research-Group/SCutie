# [Putting the Object Back into Video Object Segmentation](https://hkchengrex.github.io/Cutie)

[Ho Kei Cheng](https://hkchengrex.github.io/), [Seoung Wug Oh](https://sites.google.com/view/seoungwugoh/), [Brian Price](https://www.brianpricephd.com/), [Joon-Young Lee](https://joonyoung-cv.github.io/), [Alexander Schwing](https://www.alexander-schwing.de/)

University of Illinois Urbana-Champaign and Adobe

CVPR 2024, Highlight

[[arXiV]](https://arxiv.org/abs/2310.12982) [[PDF]](https://arxiv.org/pdf/2310.12982.pdf) [[Project Page]](https://hkchengrex.github.io/Cutie/) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1yo43XTbjxuWA7XgCUO9qxAi7wBI6HzvP?usp=sharing)

## Highlight

Cutie is a video object segmentation framework -- a follow-up work of [XMem](https://github.com/hkchengrex/XMem) with better consistency, robustness, and speed.
This repository contains code for standard video object segmentation and a GUI tool for interactive video segmentation.
The GUI tool additionally contains the "permanent memory" (from [XMem++](https://github.com/max810/XMem2)) option for better controllability.

![overview](https://imgur.com/k84c965.jpg)

## Demo Video

https://github.com/hkchengrex/Cutie/assets/7107196/83a8abd5-369e-41a9-bb91-d9cc1289af70

Source: https://raw.githubusercontent.com/hkchengrex/Cutie/main/docs/sources.txt

## Installation

Tested on Ubuntu only.

**Prerequisite:**

- Python 3.8+
- PyTorch 1.12+ and corresponding torchvision

**Clone our repository:**

```bash
git clone https://github.com/hkchengrex/Cutie.git
```

**Install with pip:**

```bash
cd Cutie
pip install -e .
```

(If you encounter the File "setup.py" not found error, upgrade your pip with pip install --upgrade pip)

**Download the pretrained models:**

```python
python cutie/utils/download_models.py
```

## Quick Start

### Scripting Demo

This is probably the best starting point if you want to use Cutie in your project. Hopefully, the script is self-explanatory (additional comments in `scripting_demo.py`). If not, feel free to open an issue. For more advanced usage, like adding or removing objects, see `scripting_demo_add_del_objects.py`.

```python
@torch.inference_mode()
@torch.cuda.amp.autocast()
def main():

    cutie = get_default_model()
    processor = InferenceCore(cutie, cfg=cutie.cfg)
    # the processor matches the shorter edge of the input to this size
    # you might want to experiment with different sizes, -1 keeps the original size
    processor.max_internal_size = 480

    image_path = './examples/images/bike'
    images = sorted(os.listdir(image_path))  # ordering is important
    mask = Image.open('./examples/masks/bike/00000.png')
    palette = mask.getpalette()
    objects = np.unique(np.array(mask))
    objects = objects[objects != 0].tolist()  # background "0" does not count as an object
    mask = torch.from_numpy(np.array(mask)).cuda()

    for ti, image_name in enumerate(images):
        image = Image.open(os.path.join(image_path, image_name))
        image = to_tensor(image).cuda().float()

        if ti == 0:
            output_prob = processor.step(image, mask, objects=objects)
        else:
            output_prob = processor.step(image)

        # convert output probabilities to an object mask
        mask = processor.output_prob_to_mask(output_prob)

        # visualize prediction
        mask = Image.fromarray(mask.cpu().numpy().astype(np.uint8))
        mask.putpalette(palette)
        mask.show()  # or use mask.save(...) to save it somewhere


main()
```

### Interactive Demo

Start the interactive demo with:

```bash
python interactive_demo.py --video ./examples/example.mp4 --num_objects 1
```

[See more instructions here](docs/INTERACTIVE.md).
If you are running this on a remote server, X11 forwarding is possible. Start by using `ssh -X`. Additional configurations might be needed but Google would be more helpful than me.

![demo](https://i.imgur.com/nqlYqTq.jpg)

(For single video evaluation, see the unofficial script `scripts/process_video.py` from https://github.com/hkchengrex/Cutie/pull/16)

## Training and Evaluation

1. [Running Cutie on video object segmentation data.](docs/EVALUATION.md)
2. [Training Cutie.](docs/TRAINING.md)

## Citation

```bibtex
@inproceedings{cheng2023putting,
  title={Putting the Object Back into Video Object Segmentation},
  author={Cheng, Ho Kei and Oh, Seoung Wug and Price, Brian and Lee, Joon-Young and Schwing, Alexander},
  booktitle={arXiv},
  year={2023}
}
```

## References

- The GUI tools uses [RITM](https://github.com/SamsungLabs/ritm_interactive_segmentation) for interactive image segmentation. This repository also contains a redistribution of their code in `gui/ritm`. That part of code follows RITM's license.

- For automatic video segmentation/integration with external detectors, see [DEVA](https://github.com/hkchengrex/Tracking-Anything-with-DEVA).

- The interactive demo is developed upon [IVS](https://github.com/seoungwugoh/ivs-demo), [MiVOS](https://github.com/hkchengrex/MiVOS), and [XMem](https://github.com/hkchengrex/XMem).

- We used [ProPainter](https://github.com/sczhou/ProPainter) in our video inpainting demo.

- Thanks to [RTIM](https://github.com/SamsungLabs/ritm_interactive_segmentation) and [XMem++](https://github.com/max810/XMem2) for making this possible.



----

## Workspaces e imagens compartilhadas (fork local)

Desde nov/2026, as imagens de cada cena ficam guardadas **uma única vez**, e os workspaces
apontam para elas por link simbólico, no mesmo esquema do `forks/Colmap`
(`data/reconstructions/` + `workspaces/`):

```
SCutie/
├── data/reconstructions/
│   ├── iph_solo_superior_ds15/images/   # 4207 imagens (cópia real, canônica)
│   └── iph_solo_inferior_ds15/images/   # 1270 imagens (cópia real, canônica)
│
└── workspaces/
    ├── iph_solo_superior_ds15_v10/
    │   ├── images -> ../../data/reconstructions/iph_solo_superior_ds15/images
    │   ├── masks/  soft_masks/  visualization/  *.json   # próprios de cada versão
    └── ...
```

Só `images/` é compartilhada. `masks/`, `soft_masks/`, `visualization/` e os `*.json` são
próprios de cada versão e continuam sendo pastas reais.

### Criar um workspace novo (passo extra obrigatório)

1. **Antes de abrir o SCutie**, ligue as imagens da cena ao workspace novo:

   ```bash
   make link-images src=iph_solo_superior_ds15 dest=iph_solo_superior_ds15_v11
   ```

   Isso cria `workspaces/<dest>/` (se ainda não existir) e o link relativo
   `images -> ../../data/reconstructions/<src>/images`.

2. Só então abra:

   ```bash
   make start workspace=iph_solo_superior_ds15_v11
   ```

> ⚠️ Se o SCutie for aberto num workspace **sem** `images/`, ele extrai o vídeo (ou copia as
> imagens) e cria de novo uma cópia física de ~0,3–1,1 GB. Se isso acontecer por engano,
> apague a pasta `images/` criada e rode o `make link-images`.

Para derivar uma versão nova de uma existente, use `make clone-workspace src=... dest=...`:
ele usa `cp -r`, que copia o link como link, então o clone continua apontando para as
imagens canônicas. **Não** clone com `cp -rL` nem pelo gerenciador de arquivos, que
duplicam as imagens.

Uma cena nova (outro vídeo) precisa primeiro da sua pasta canônica:
`data/reconstructions/<base>/images/` com os quadros extraídos uma única vez.

### Conferir os links

```bash
make check-workspaces
```

Lista cada workspace como 🔗 (link), 📁 (cópia física) ou ❌ (link quebrado; sai com erro).

### Publicar no Colmap

```bash
make publish-workspace-to-colmap path=iph_solo_superior_ds15 name=iph_solo_superior_ds15_v
```

O publish usa `cp -rL`: resolve o link e copia as imagens de verdade para
`forks/Colmap/workspaces/<name>/`, porque o link relativo não existiria do lado do Colmap.

Ele também grava `forks/Colmap/workspaces/<name>/origin.json`, com o workspace do SCutie
de onde a publicação saiu:

```json
{
    "scutie": "iph_solo_superior_ds15_v10"
}
```

A ideia é empilhar proveniência nesse arquivo: etapas seguintes podem acrescentar as suas
chaves sem apagar as anteriores. Workspaces publicados antes de nov/2026 não têm esse arquivo.

Por fim, o publish acrescenta `"scene_frame": "gravity"` ao `workspace_config.json` **do
workspace publicado** (o do SCutie não muda; as outras chaves, como a escala, são mantidas).
Assim o Colmap gera a cena no referencial de gravidade, o padrão desde nov/2026. Para o
referencial antigo, apague essa chave no workspace do Colmap antes de rodar o pipeline.

Depois do publish, ainda no Colmap, ligue a reconstrução (`sparse`/`dense`):

```bash
cd ../Colmap && make clone-recon-data src=iph_solo_superior_ds15 dest=<name>
```

## Event log (registro de anotação)

O SCutie grava um registro de auditoria da anotação em `workspaces/<nome>/events.jsonl` (uma
linha JSON por evento, só acrescentada, nunca reescrita) e o estado de proveniência por
quadro/objeto em `workspaces/<nome>/provenance.json`. O registro só lê o estado da ferramenta:
máscaras, `clicks.json` e os demais arquivos saem iguais com ele ligado ou desligado.

- **Quando liga:** só em workspace novo (`masks/` ausente ou vazia) ou que já tenha
  `events.jsonl`. Num workspace que já tem máscaras e não tem log nada é criado: a ferramenta
  avisa uma vez na barra de mensagens e segue normalmente. Os workspaces existentes nunca são
  escritos pelo log.
- **Desligar:** `event_log: False` em `cutie/config/gui_config.yaml`.
- **Conferir um log:** `python scripts/event_log_check.py workspaces/<nome>`. Imprime as
  contagens por evento, as sessões sem `session_end`, a cauda truncada, as falhas de `seq` e se
  `provenance.json` bate com o log. Uma linha cortada seguida de `session_start` ou de uma linha
  offline (sessão que caiu no meio da escrita) vai para `truncated_before_resume` e não conta como
  erro. Sai com 1 se houver falha de `seq` ou outra linha JSON inválida; com 2 se o workspace não
  tiver `events.jsonl`.
- **Paridade ligado × desligado:** no env do GUI, rode

  ```bash
  QT_QPA_PLATFORM=offscreen python scripts/event_log_parity.py --images <pasta com quadros> --out <pasta temporária>
  ```

  O script copia os quadros para três workspaces novos (`off_a`, `off_b`, `on`) e roda neles a
  mesma sessão (cliques, pincel, propagação, reset, troca de quadro), cada uma num processo
  próprio. Depois compara byte a byte todos os arquivos, menos `events.jsonl` e
  `provenance.json`, e mostra o custo do log. A pasta de origem só é lida. Esperado:
  `off_a vs on: 0 diffs`.
- **Como ler o log:**
  - `continuity: gap` no `session_start` significa "possíveis edições fora do log": alguma
    máscara é mais nova que `events.jsonl` por mais de 30 s (a tolerância cobre gravações
    assíncronas de máscara e cópias com `cp -r`). O valor bruto fica em `max_mask_minus_log_s`.
  - `provenance_match: false` é esperado depois de uma sessão anormal (sem `session_end`) até o
    próximo fechamento limpo ou checkpoint (`provenance.json` é salvo ao abrir um workspace com
    log, ao fim de cada propagação, ao trocar de quadro e ao fechar).
  - `latency_ms` (cliques) é tempo de parede do host, sem sincronizar a GPU.
  - `propagation_started` sem `propagation_ended` correspondente indica que a propagação abortou
    com exceção.
  - `derived_from` (spec §5.9) não está implementado; fica para depois.
