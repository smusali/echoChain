# echoChain brand

The mark is opposing violet crescents with outer ripples. It is label-free. Keep the project name as separate accessible text.

## Palette

- Primary `#572549`
- Accent `#A671A4`
- Detail `#D0ACC9`
- Dark surfaces use `logo-dark.svg` and `favicon-dark.svg`

## Files

- `logo-color.svg`, `logo-dark.svg`, `logo-mono-black.svg`, and `logo-mono-white.svg` are the editable masters. They contain paths and shapes, not embedded rasters or external fonts.
- `logo-color-128.png`, `logo-color-256.png`, `logo-color-512.png`, `logo-color-1024.png`, and the matching `logo-dark-*.png` files are transparent exports.
- `favicon-color.svg`, `favicon-dark.svg`, and `favicon.ico` are the simplified mark for 16 to 48 px. The favicon is two crescents and one ripple.
- `icon-color-180.png` is the Apple touch icon. `icon-color-192.png` and `icon-color-512.png` are the manifest icons.
- `social-color-1280x640.png` is the GitHub repository social preview. `social-color-1200x630.png` is the Open Graph and Twitter image.
- `site.webmanifest` names the docs-site icons.

README and PyPI load `logo-color-256.png` and `logo-dark-256.png` from `https://raw.githubusercontent.com/smusali/echoChain/main/assets/brand/`. Do not rename or move those two files. Published PyPI pages keep resolving those URLs.

## Usage

- Keep at least 8% clear space around the mark.
- Do not stretch, rotate, recolor, or add a wordmark inside the symbol.
- Use `logo-color.svg` on light backgrounds and `logo-dark.svg` on dark backgrounds.
- Use the simplified favicon at 16 to 48 px.
- Prefer SVG on the docs site and PNG on PyPI and other registries.
- The docs header uses `logo-dark.svg` because the header background is the primary plum.

## Surfaces without a custom icon

PyPI has no project icon field. The package listing shows the README logo in the long description.

GitHub repository social preview has no write API. After merge, open `https://github.com/smusali/echoChain/settings`, click **Edit** under **Social preview**, click **Upload an image...**, and choose `social-color-1280x640.png`.

## License

The MIT license covers the code. It lets anyone copy, modify, and redistribute the software. It does not grant the right to use the echoChain name or this mark as another product's identity.

Showing the mark to refer to this project is fine. A fork that ships modified code should use its own name and its own logo. The name and artwork stay reserved so readers can tell this project from a modified copy.
