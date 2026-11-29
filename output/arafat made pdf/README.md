# Six slide thesis presentation and scripts

Published 29 November 2026. These files preserve the supplied presentation,
the subsequent revisions and both script lengths. The student reports that
the presentation is complete; this does not record committee approval or
submission of signed proposal forms.

## Current files

- [Expanded deck with restored speaker notes](Color_Constancy_Thesis_Progress_Expanded_Notes_Restored.pptx)
- [Expanded Word script](Color_Constancy_Thesis_Progress_Speaking_Script_Expanded.docx)
- [Expanded plain-text script](Color_Constancy_Thesis_Progress_Script_Expanded.txt)
- [Six slide previews](slide_previews)
- [Native PowerPoint verification](Notes_Restoration_Verification.json)

The expanded script has 331 words across six slides. Its timings are targets,
not measured speaking durations. Rehearse with animation clicks and pauses to
stay within the three-minute presentation limit.

On 29 November the saved `Expanded_With_Notes` deck contained empty note bodies.
The `Expanded_Notes_Restored` copy restores the script in each slide's Notes.
Every other package part is byte-identical to the saved deck. Native PowerPoint
confirmed all six scripts and the same 131 animation effects. The source deck
was not modified.

## Retained versions

| Files | Description |
|---|---|
| [Original PPTX](Color_Constancy_Thesis_Progress.pptx) and [original script](Color_Constancy_Thesis_Progress_Script.txt) | Supplied six-slide presentation and script |
| [Revised deck with Notes](Color_Constancy_Thesis_Progress_Revised_With_Notes.pptx) | Corrected gate-input wording, revised closing milestone and shorter speaker script |
| [Shorter Word script](Color_Constancy_Thesis_Progress_Speaking_Script.docx) and [plain text](Color_Constancy_Thesis_Progress_Script_Revised.txt) | Earlier 296-word revision |
| [Saved expanded deck](Color_Constancy_Thesis_Progress_Expanded_With_Notes.pptx) | Supplied saved state retained, with empty Notes |

The model estimates global illumination from XYZRGB points. It does not output
a depth map. The pilot does not establish a gating improvement, and no new
training was performed to publish or restore these files. The registered thesis
title remains unchanged pending supervisor confirmation of the research scope.

The earlier reports, forms, figures and research package are linked in the
[repository guide](../../FRIEND_START_HERE.md). The original PCCC paper is linked
from [source attribution](../../THIRD_PARTY.md); the authors' paper PDF is not
mirrored here.

## Restore empty notes in another copy

From the repository root, use a new output filename:

```powershell
python scripts/restore_presentation_notes.py --source "output/arafat made pdf/Color_Constancy_Thesis_Progress_Expanded_With_Notes.pptx" --script defense_2026_11_25/arafat_speaker_content.json --output "output/arafat made pdf/Notes_Restored_Copy.pptx"
```

The script refuses to overwrite the source or a pre-existing output and only
fills empty note bodies. It never changes slide text, design or animation.
