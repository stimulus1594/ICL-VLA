"""Write references.bib from arXiv metadata (titles and authors exactly as on arXiv) plus a few manual entries.

    curl -sS "https://export.arxiv.org/api/query?id_list=<ids>&max_results=60" -o /tmp/arxiv_meta.xml
    python scripts/make_bib.py /tmp/arxiv_meta.xml [/tmp/arxiv_meta2.xml ...] > references.bib

The arXiv ids are the keys of KEYS below; they can be split over several query files.
Venues are added only where we are confident; everything else stays an arXiv preprint.
TODO before submission: re-check every venue and replace preprints by peer-reviewed versions where they exist.
"""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET

NS = {"a": "http://www.w3.org/2005/Atom"}

KEYS = {  # arXiv id -> (bib key, venue dict or None)
    "2609.06852": ("ding2026contextflow", None),
    "2410.24164": ("black2024pi0", {"booktitle": "Robotics: Science and Systems (RSS)", "year": "2025"}),
    "2504.16054": ("pi2025pi05", None),
    "2306.03310": ("liu2023libero", {"booktitle": "Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track", "year": "2023"}),
    "2508.02062": ("sridhar2025ricl", None),
    "2408.15980": ("fu2024icrt", None),
    "2502.19645": ("kim2025oft", None),
    "2406.09246": ("kim2024openvla", {"booktitle": "Conference on Robot Learning (CoRL)", "year": "2024"}),
    "2403.12943": ("jain2024vid2robot", {"booktitle": "Robotics: Science and Systems (RSS)", "year": "2024"}),
    "2305.06289": ("chanesane2023vip", {"booktitle": "IEEE International Conference on Robotics and Automation (ICRA)", "year": "2023"}),
    "2605.24934": ("wang2026humanego", None),
    "2306.14892": ("lee2023dpt", {"booktitle": "Advances in Neural Information Processing Systems (NeurIPS)", "year": "2023"}),
    "2210.14215": ("laskin2023ad", {"booktitle": "International Conference on Learning Representations (ICLR)", "year": "2023"}),
    "2606.30457": ("patel2026bpp", None),
    "2608.26103": ("zhou2026zerowam", None),
    "2607.15275": ("jiang2026robottt", None),
    "2610.32094": ("zhou2026tttvla", None),
    "2611.08698": ("macesanu2026victr", None),
    "2609.07581": ("yang2026icivla", None),
    "2610.05492": ("liu2026retrieval", None),
    "2303.15343": ("zhai2023siglip", {"booktitle": "IEEE/CVF International Conference on Computer Vision (ICCV)", "year": "2023"}),
    "2407.07726": ("beyer2024paligemma", None),
    "2103.03206": ("jaegle2021perceiver", {"booktitle": "International Conference on Machine Learning (ICML)", "year": "2021"}),
    "2210.02747": ("lipman2023flow", {"booktitle": "International Conference on Learning Representations (ICLR)", "year": "2023"}),
    "2403.08295": ("gemma2024", None),
    "2004.07780": ("geirhos2020shortcut", {"journal": "Nature Machine Intelligence", "volume": "2", "pages": "665--673", "year": "2020"}),
    "1905.11979": ("dehaan2019causal", {"booktitle": "Advances in Neural Information Processing Systems (NeurIPS)", "year": "2019"}),
    "2010.14876": ("wen2020copycat", {"booktitle": "Advances in Neural Information Processing Systems (NeurIPS)", "year": "2020"}),
    # critic, value learning and self-improvement
    "2206.07568": ("eysenbach2022crl", {"booktitle": "Advances in Neural Information Processing Systems (NeurIPS)", "year": "2022"}),
    "2610.14953": ("huang2026caucrl", None),
    "2606.21406": ("chen2026dgac", None),
    "2511.14759": ("pi2025pistar", None),
    "2505.23458": ("frans2025cfgrl", None),
    "2410.13816": ("nakamoto2024vgps", {"booktitle": "Conference on Robot Learning (CoRL)", "year": "2024"}),
    "2506.17811": ("kwok2025robomonkey", None),
    "2610.19517": ("shi2026vlrla", None),
    "2606.25215": ("lian2026reflective", None),
    "2603.24060": ("li2026roboharness", None),
    "2411.04549": ("ma2025gvl", {"booktitle": "International Conference on Learning Representations (ICLR)", "year": "2025"}),
    "2210.00030": ("ma2023vip", {"booktitle": "International Conference on Learning Representations (ICLR)", "year": "2023"}),
    "2306.00958": ("ma2023liv", {"booktitle": "International Conference on Machine Learning (ICML)", "year": "2023"}),
    "2506.18088": ("chen2025robotwin2", None),
    "2608.30880": ("chen2026zeva", None),
    # VLM critics (E1.3), added 2026-12-13
    "2511.21631": ("bai2025qwen3vl", None),
    "2106.09685": ("hu2022lora", {"booktitle": "International Conference on Learning Representations (ICLR)", "year": "2022"}),
    "2402.03300": ("shao2024deepseekmath", None),
    "2601.00675": ("lee2026roboreward", None),
    "2603.28730": ("schroeder2026soler1", None),
    "2603.02115": ("liang2026robometer", None),
}

MANUAL = r"""
@misc{liberoego2026,
  author       = {{LIBERO-Ego}},
  title        = {{LIBERO-Ego}: egocentric human demonstrations for the {LIBERO} tasks},
  howpublished = {\url{https://huggingface.co/datasets/LIBERO-Ego/LIBERO-Ego}},
  note         = {Dataset; project page \url{https://libero-ego.github.io}},
  year         = {2026}
}

@misc{openpi2025,
  author       = {{Physical Intelligence}},
  title        = {openpi},
  howpublished = {\url{https://github.com/Physical-Intelligence/openpi}},
  year         = {2025}
}

@article{mcnemar1947,
  author  = {McNemar, Quinn},
  title   = {Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages},
  journal = {Psychometrika},
  volume  = {12},
  number  = {2},
  pages   = {153--157},
  year    = {1947}
}

@article{wilson1927,
  author  = {Wilson, Edwin B.},
  title   = {Probable Inference, the Law of Succession, and Statistical Inference},
  journal = {Journal of the American Statistical Association},
  volume  = {22},
  number  = {158},
  pages   = {209--212},
  year    = {1927}
}

@misc{gxllll2026failure,
  author       = {{gxllll}},
  title        = {libero\_failure},
  howpublished = {\url{https://huggingface.co/datasets/gxllll/libero_failure}},
  note         = {Hugging Face dataset, accessed November 2026},
  year         = {2026}
}

@misc{minhao2026branch,
  author       = {{Minhao-VWM-metrics}},
  title        = {libero-branch-rollouts},
  howpublished = {\url{https://huggingface.co/datasets/Minhao-VWM-metrics/libero-branch-rollouts}},
  note         = {Hugging Face dataset, accessed November 2026},
  year         = {2026}
}
"""


def tex_title(t: str) -> str:
    t = t.replace("$π_0$", r"$\pi_0$").replace("$π_{0.5}$", r"$\pi_{0.5}$").replace("$π^{*}_{0.6}$", r"$\pi^{*}_{0.6}$")
    t = t.replace("&", r"\&")
    return "{" + t + "}"  # double braces keep the capitalisation exactly as on arXiv


def name(n: str) -> str:
    n = n.strip()
    if n in ("Physical Intelligence", "Gemma Team"):
        return "{" + n + "}"
    return n


def main(paths: list[str]) -> None:
    entries = [e for p in paths for e in ET.parse(p).getroot().findall("a:entry", NS)]
    out = ["% Generated by scripts/make_bib.py from arXiv metadata. Do not edit by hand; edit the script instead.\n"]
    seen = set()
    for e in entries:
        aid = re.sub(r"v\d+$", "", e.find("a:id", NS).text.rsplit("/", 1)[-1])
        if aid not in KEYS or aid in seen:
            continue
        seen.add(aid)
        key, venue = KEYS[aid]
        title = tex_title(" ".join(e.find("a:title", NS).text.split()))
        authors = [name(a.find("a:name", NS).text) for a in e.findall("a:author", NS)]
        if len(authors) > 10:
            authors = authors[:10] + ["others"]
        year = e.find("a:published", NS).text[:4]
        fields = {"title": title, "author": " and ".join(authors)}
        if venue and "journal" in venue:
            kind = "article"
            fields.update(venue)
        elif venue:
            kind = "inproceedings"
            fields.update(venue)
        else:
            kind = "article"
            fields.update({"journal": f"arXiv preprint arXiv:{aid}", "year": year})
        fields["eprint"] = aid
        fields["archivePrefix"] = "arXiv"
        body = ",\n".join(f"  {k:<13} = {{{v}}}" if not v.startswith("{") else f"  {k:<13} = {{{v}}}"
                          for k, v in fields.items())
        out.append(f"@{kind}{{{key},\n{body}\n}}\n")
    missing = sorted(set(KEYS) - seen)
    if missing:
        sys.exit(f"missing arXiv ids: {missing}")
    out.append(MANUAL)
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1:])
