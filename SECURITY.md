# Security

## Report a vulnerability

Do not open a public issue for a security problem. Use the private report function of GitHub:
the **Security** tab of the repository, then **Report a vulnerability**. We answer within
7 days.

Examples of security problems:

- a way to make Trawler open, run or download content of a scanned page;
- a way for a web page to change settings or read data through the local web app;
- a way to make Trawler send data (keys, the store, the scam list) to an unexpected host;
- an unsafe load of a model file or of a downloaded file.

## The safety rules of the design

Trawler examines scam pages. These rules protect the person who runs it:

1. **Trawler never opens a scanned page.** It reads only the evidence that a source has
   already stored, for example the saved HTML and the result of a urlscan.io scan. It does not
   run the JavaScript of a page and does not follow its links.
2. **Trawler submits nothing.** It does not send new scans to a scan service, and it does not
   report sites to blocklists automatically. The found sites go to a local export. You decide
   what to do with them.
3. **The local web app is local.** It listens on `127.0.0.1` only, checks the `Host` and
   `Origin` headers, and shows each URL of a scanned page as text, never as a link. Do not make
   it available on a network.
4. **Model files are checked.** A model from the model store loads only when its SHA-256 hash
   matches the store index, and only in a format that cannot run code.
5. **Keys stay in the environment or in files outside the repository.** Never commit a key.

## When you report a scam site in an issue

Do not paste a live scam URL as a link. Write it in a safe form, for example
`hxxps://example[.]com/login`.
