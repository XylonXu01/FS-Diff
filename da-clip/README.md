# DA-CLIP for FS-Diff

This is the ViT-B/32 encoder used by FS-Diff, adapted from [DA-CLIP](https://arxiv.org/abs/2310.01018) and [OpenCLIP](https://github.com/mlfoundations/open_clip).
The two fixed text prompts are encoded with their original CLIP token IDs.
See the [project README](../README.md) for checkpoint placement and usage.

## Citing

If you found this repository useful, please consider citing:

```bibtex
@article{luo2023controlling,
  title={Controlling Vision-Language Models for Universal Image Restoration},
  author={Luo, Ziwei and Gustafsson, Fredrik K and Zhao, Zheng and Sj{\"o}lund, Jens and Sch{\"o}n, Thomas B},
  journal={arXiv preprint arXiv:2310.01018},
  year={2023}
}
```

```bibtex
@inproceedings{Radford2021LearningTV,
  title={Learning Transferable Visual Models From Natural Language Supervision},
  author={Alec Radford and Jong Wook Kim and Chris Hallacy and A. Ramesh and Gabriel Goh and Sandhini Agarwal and Girish Sastry and Amanda Askell and Pamela Mishkin and Jack Clark and Gretchen Krueger and Ilya Sutskever},
  booktitle={ICML},
  year={2021}
}
```
