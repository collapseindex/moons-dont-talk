# Third-party components

## Fredoka

The dashboard embeds the Fredoka typeface, subsetted and compressed to WOFF2,
as base64 inside every generated HTML file. It is inlined rather than linked
because the dashboard promises that opening it makes no network request, and a
`<link>` to a font CDN would quietly break that.

- Copyright the Fredoka Project Authors (https://github.com/hafontia/Fredoka)
- Licensed under the SIL Open Font License, Version 1.1
- Full licence: https://openfontlicense.org

The OFL permits embedding in a document. The font is not sold, and it is not
distributed under a Reserved Font Name other than its own.

Regenerate the embedded subset with:

    python tools/build_font.py /path/to/fredoka/ttfs

`fontTools` and `brotli` are needed for that build step only. `mdt` itself
still depends on nothing but PyYAML.
