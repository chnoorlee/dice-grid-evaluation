# Mindboggle-101 post-scoring audit

The historical protocol is preserved at SHA-256 `4447880d8e081cf80f8741ea23349133b1b72ee9054dc9978ea84c61aee80675`. The dated local copies support a protocol receipt before the archived score table. Pilot and inference preparation artifacts predate that receipt, and the protocol contains a retrospective implementation description. The record does not establish an independent preregistration or a protocol freeze before every inference call.

The cohort extends the evaluator beyond UltraCortex. The FastSurferVINN publication already evaluated 78 isotropic Mindboggle-101 volumes. Its training data include OASIS-1, and Mindboggle's OASIS-TRT-20 component originates from the OASIS-1 reliability cohort. Participant overlap for the exact released weights could not be verified. The Mindboggle manual cortical labels were initialized using the FreeSurfer pipeline. FastSurferVINN training targets and most of the SynthSeg training label maps also use FreeSurfer outputs. These relationships limit interpretation of the candidate score differences. [FastSurferVINN study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9801435/) · [Mindboggle-101 study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3514540/) · [SynthSeg study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10154424/)

## Exploratory checks

Colin27 is a template volume. Its two hemispheres provide the only positive exact SynthSeg-minus-FastSurfer margins and all 10 joint sign certificates (8 exceed the 0.005 margin). The full series has 0 strict reversals over 1,568 coarse comparisons. The remaining 97 volumes provide 1,552 coarse comparisons with 0 strict reversals and 0 sign certificates. The historical sensitivity excluding the two test–retest-designated source groups retains Colin27. These groups are identified by their release names, and the unit of the analysis is the volume.

The 21 MMRR volumes with 1.2 × 1 × 1 mm references and 1 mm isotropic model outputs supply the unequal-spacing subgroup. Their two model lattices also have distinct origins modulo voxel spacing. They contribute 42 reference-grid and 336 coarse-grid contrasts, with 0 strict reversals and 0 sign certificates. Mean reference-grid center-sampling error over both models was 2.70 Dice points. The subgroup uses a 1e-6 mm audit threshold to classify spacing and origin congruence.

## Independent numerical implementation

`verify_mindboggle_direct.py` evaluates the lexicographically first supported MMRR-21 volume, MMRR-21-1, using explicit foreground-cell pair intersections in a world-axis coordinate frame and direct index lookup at comparison-grid centers. It matched four original exact Dice scores within 8.2e-14 and reproduced four reference-grid and 32 coarse-grid center Dice scores exactly. See `outputs/mindboggle_run/mindboggle_direct_check.json`.
