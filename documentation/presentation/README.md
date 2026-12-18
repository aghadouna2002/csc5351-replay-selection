# Presentation and final analysis

The slides preserve the project presentation. The final paper qualifies three points from the talk.

* Slide 4 shows target weights. With ten slots, the largest-remainder rule assigns four low, five mid and one high. The uncertainty score is the entropy of the mean probability vector.
* Slide 5 counts 90 GPU replay runs across five seeds and six control runs across three seeds. Pairing uses only shared seeds within the same setting.
* Slides 6 and 9 concern the rule that prioritizes the highest-entropy 5%. When there are too few such images, it fills the remaining slots from neighboring ranks. H2 is only partly supported. The loss was greatest at the largest GPU budget. This comparison does not establish that excluding every high-entropy example is optimal.
