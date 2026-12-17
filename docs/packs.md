# Country packs

A country pack holds all the local knowledge that Trawler needs for one country. The engine
has no country-specific text: a new country needs a new pack, not new code.

The built-in pack `hu` (Hungary) is the example. Read it next to this guide:
[trawler/packs/hu/pack.yaml](../trawler/packs/hu/pack.yaml) and
[trawler/packs/hu/brands.yaml](../trawler/packs/hu/brands.yaml).

## Make a pack

```
trawler pack new de --name Germany --language de     # writes packs/de/pack.yaml and brands.yaml
trawler pack check packs/de                           # errors and warnings
```

Then set `pack: packs/de` in `trawler.yaml`. The check gives:

- **errors** when the pack does not load (a missing field, a wrong format). Trawler does not
  start with such a pack.
- **warnings** when the pack loads but a part is missing or doubtful (TODO places, no lure words,
  no licensed casino domains, a domain that does not look like a domain).

Plan some hours of work. The quality of the pack decides how many scams the free stages find.

## What each part does

### pack.yaml

| Field | What it does | Where to find it |
| --- | --- | --- |
| `country`, `country_name` | The ISO 3166 code and the name. | |
| `languages` | The ISO 639-1 codes of the page languages. The source searches all pages in these languages. | |
| `tlds` | The top-level domains of the country. A hostname label such as `de` counts as local context for the matcher. | |
| `title_phrases` | For each brand id: the names that appear in page titles. A source also searches them on pages in other languages (many scam pages have a wrong or empty language). Give accented and plain forms. | The brand's own site and its SMS texts. |
| `lure_words` | Words in a page title that make an old domain suspicious (a hacked old site): parcel, customs, fine, payment, login, card, refund. | Warnings of the police, the national CERT and the banks. |
| `gambling_words` | Words of casino pages. | |
| `intl_brands` | International brands that are not in `brands.yaml`. They count as a brand sign only on a page in a pack language. | |
| `institutions`, `typical_scams` | Facts for the LLM, one on each line, in English. Name the real domains of the institutions. | National CERT, police, consumer protection. |
| `verify_hints` | Local examples for the rules of the LLM. Add one each time the review finds an LLM error. | Your review. |
| `gambling.authority`, `gambling.licensed_domains` | The domains of licensed operators are never listed as scams. | The official register of the gambling authority. |

### brands.yaml

The brand list drives the hostname matcher, the filter and the LLM prompt.

- **Which brands:** the brands that scams copy in this country. Start with the national post
  and the parcel companies, the tax office, the police, the government login, the banks, the
  mobile operators, the energy companies and the marketplaces. The warnings of the national
  CERT and of the banks name them.
- **`domains`: all legitimate registered domains of the brand.** A page on one of these is
  never a scam. A missing domain makes false matches; check each list on the brand's own site.
- **`tokens`:** the strings to find in hostnames, in lower case and without accents. A token
  of 6 characters or more matches inside a label and with near spellings. A shorter token
  matches only as a complete part of a label, and only with context.
- **`exact_tokens`:** short tokens that are also common words (for example a bank called
  "One"). They need local context: a country label or a local lure word.
- **`ignore_words`:** common words that contain a token, for example "revolution" contains
  "revolut".
- **`scope`:** `national` (only in this country) or `international` (also abroad). An
  international brand needs local context before it counts, because it has many real sites
  abroad.
- **`global.lures.local`:** the lure words of the country in hostnames, without accents.
  `global.lures.english` holds the international ones.

## Test the pack

1. `trawler pack check packs/de` until no error and no important warning is left.
2. A new country has no classifier of its own yet. The Hungarian hybrid model sends most
   foreign-language pages to the LLM (low confidence), so start with a low LLM budget and watch
   the referral share on the dashboard.
3. After some days, review a sample in the web app (Review). Each LLM error that a local fact
   explains becomes a `verify_hints` line.
4. Look at the dashboard: the share of pages that pass the filter, and the brand scams that the
   matcher found.

## Share the pack

A pack contains only public facts: brand names, their real domains, words, and the gambling
register. You can send it as a pull request. Do not put real scam hostnames in a pack or in a
test: use names under `.example`.
