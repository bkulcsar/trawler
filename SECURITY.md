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
3. **The web app shows collected content only as text.** Every value from a scanned page
   (hostname, URL, title, page text, LLM reasons) is set as text in the browser, never as HTML.
   A strict Content-Security-Policy allows only the scripts and styles of the app: no inline
   script, no frames, no external resources. A URL of a scanned page is never a link. A
   screenshot is a PNG file from the data folder, never an address of the scanned page.
   On the local network the web app needs a password (`TRAWLER_WEB_PASSWORD`); without one it
   listens on `127.0.0.1` only. The session cookie is `HttpOnly` and `SameSite=Strict`, each
   change needs a same-origin request with the `X-Trawler` header, and wrong passwords are
   limited. Do not make the web app available on the internet: it has no TLS and one password.
4. **Model files are checked.** The classifier artifact loads only when the SHA-256 hashes of
   all its files match its manifest. The S3 model is a skops file that loads only listed
   scikit-learn types, never a pickle; BERT is an ONNX file.
5. **Keys stay in the environment or in files outside the repository.** Never commit a key.

## When you report a scam site in an issue

Do not paste a live scam URL as a link. Write it in a safe form, for example
`hxxps://example[.]com/login`.
