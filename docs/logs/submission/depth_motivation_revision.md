# Depth motivation revision — 2026-11-29

The paper now states why relative depth was considered: RGB appearance can leave surface shape and occlusion order ambiguous when placing a gripper. The intended longer-term design is to expose estimated depth to the vision-language model, either as another input or through a jointly trained depth-prediction head. The time-limited experiment instead uses offline Depth Anything V2 targets to supervise the trainable visual adapter on frozen DINOv2 features.

The distinction is essential: neither DINOv2 nor Florence-2 weights were fine-tuned in the reported depth runs. The depth teacher and auxiliary head are absent from inference. The paper identifies depth-conditioned vision-language grounding as untested, and retains the original Dense checkpoint because the adapter-only ablation did not establish a reliable gain.

Changed manuscript passages: Introduction (motivation and intended route), Method (exact gradient path and scope), Conclusion (interpretation and next research direction). No model, result, split, or table number changed. The rebuilt `Yaohui_Feng.pdf` has two US-letter pages including references, and the LaTeX build log reports no overfull boxes or unresolved references.
