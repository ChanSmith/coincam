# References

This bibliography cites the academic literature and open-source research that inspired CoinCAM's **Anisotropic Appearance Fabrication** pipeline (oriented micro-groove CNC engraving and real-time metallic reflectance preview).

> **Clean-Room Implementation Notice:** CoinCAM's anisotropic fabrication engine and WebGL preview are clean-room implementations written in Rust and JavaScript. No source code was copied from any of the referenced works or repositories.

---

## Primary Inspiration — Anisotropic Appearance Fabrication

- **Xavier Chermain, Cédric Zanni, Jonàs Martínez, Pierre-Alexandre Hugron, and Sylvain Lefebvre**, *"Orientable Dense Cyclic Infill for Anisotropic Appearance Fabrication"*, ACM Transactions on Graphics (SIGGRAPH 2023).
  - Open-source reference repository: [mfx-inria/anisotropic_appearance_fabrication](https://github.com/mfx-inria/anisotropic_appearance_fabrication)

---

## Core Algorithms Used in CoinCAM

- **Thibault Tricard, Semyon Efremov, Cédric Zanni, Fabrice Neyret, Jonàs Martínez, and Sylvain Lefebvre**, *"Procedural Phasor Noise"*, ACM Transactions on Graphics (SIGGRAPH 2019).
  - Oriented periodic stripe-field formulation used to synthesize locally aligned micro-groove patterns.
- **Bruno Jobard and Wilfrid Lefer**, *"Creating Evenly-Spaced Streamlines of Arbitrary Density"*, Eurographics Workshop on Visualization in Scientific Computing (1997).
  - Evenly-spaced bidirectional streamline integration used for continuous groove toolpath tracing.
- **James T. Kajiya and Timothy L. Kay**, *"Rendering Fur with Three Dimensional Textures"*, ACM SIGGRAPH (1989), and **Gregory J. Ward**, *"Measuring and Modeling Anisotropic Reflection"*, ACM SIGGRAPH (1992).
  - Tangent-based anisotropic metallic BRDF formulations used for the interactive WebGL appearance preview.

---

## Related Metal Reflectance & Specular Engraving Literature

- **Tim Weyrich, Pieter Peers, Wojciech Matusik, and Szymon Rusinkiewicz**, *"Fabricating Microgeometry for Custom Surface Reflectance"*, ACM Transactions on Graphics (SIGGRAPH 2009).
- **Felix Knöppel, Keenan Crane, Ulrich Pinkall, and Peter Schröder**, *"Stripe Patterns on Surfaces"*, ACM Transactions on Graphics (SIGGRAPH 2015).
- **Matthew Brand**, *"Specular Holography"*, Applied Optics / [arXiv:1101.0301](https://arxiv.org/abs/1101.0301) (2011).
