# brains/

`v2_trained.npz` is a small pre-trained ARTIM v2 brain (format: `artim-brain`, see `core/brain_io.py`).
It was trained for about 2.6 million ticks (curriculum level 1) from a random start with the normal learning rule;
nothing was hand-coded. Load it from the GUI with «بارگذاری مغز آموزش‌دیده».

Your own brains are NOT stored here: they go to `%USERPROFILE%\Documents\ARTIM_brains` (Windows) or
`~/ARTIM_brains`, so updating or replacing the program folder never touches them.
