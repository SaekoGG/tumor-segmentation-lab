# Publishing checklist

This is a documentation-only patch. It does not replace `src/`, model weights, datasets, or existing training outputs.

1. Back up or commit your current README and documentation locally first. Copy the new `README.md`, `docs/` and `benchmarks/` files into the existing repository root. Merge rather than erase any existing custom documentation. Existing benchmark files not in this archive should be retained.
2. Review and merge `docs/gitignore-recommended.txt` into the existing root `.gitignore`. Do not replace custom rules blindly. An ignore rule does not remove existing Git history or untrack already committed files.
3. Check `git status --short`, `git diff`, and the contents of any new files. Confirm the repository contains no raw scans, private information, secrets or large training weights. Confirm the dataset source link, original creator and attribution requirements before any dataset redistribution. Choose a separate code license if you want to grant rights to the code.
4. Commit the documentation only when reviewed:

```powershell
git add README.md docs benchmarks .gitignore
git diff --cached --stat
git diff --cached --name-only
git commit -m "Document tumor localization experiments and validation benchmarks"
```

5. If a GitHub remote is already configured and you are ready to publish, use `git push` (or configure the remote and branch first). Verify the README, figure links and tables on GitHub.

Suggested repository description: `Experimental PyTorch benchmark for tumor localization using U-Net variants, transfer learning, optimizer and loss-function ablations.`

Suggested GitHub topics: `deep-learning`, `pytorch`, `medical-imaging`, `computer-vision`, `image-segmentation`, `unet`, `resnet`, `transfer-learning`, `benchmark`.
