# Hungarian pack: lists to verify

Two lists of the Hungarian pack were written from memory and are marked `NOT VERIFIED`. Check
them against the official sources, then remove the marks. `trawler pack check hu` shows a
warning until then.

Why it matters:

- **A missing brand domain** makes false matches: a real page of the brand looks like a copy,
  and the LLM must read it.
- **A missing licensed casino** is worse: Trawler can list a legal operator as an illegal casino.

## 1. Licensed gambling operators

Source: the register of licensed operators of the Hungarian gambling authority (SZTFH,
Szabályozott Tevékenységek Felügyeleti Hatósága), on its official website.

- [ ] Put every licensed online domain into `gambling.licensed_domains` of
      [trawler/packs/hu/pack.yaml](../trawler/packs/hu/pack.yaml).
- [ ] Remove the comment "NOT VERIFIED" above the list.

## 2. Legitimate domains of the brands

Source: the brand's own website (the footer, the "about us" or the contact page), and its
official apps. Add all registered domains that the brand uses for customers: login, payment,
tracking, mobile and marketing domains.

File: [trawler/packs/hu/brands.yaml](../trawler/packs/hu/brands.yaml).

| Brand | Domains in the pack now | Checked |
| --- | --- | --- |
| Magyar Posta (MPL) | posta.hu, mpl.hu | [ ] |
| Foxpost | foxpost.hu | [ ] |
| Express One | expressone.hu | [ ] |
| GLS | gls-group.eu, gls-group.com, gls-hungary.com, gls-pakete.de | [ ] |
| DPD | dpd.hu, dpd.com, dpdgroup.com, dpd.de, dpd.co.uk | [ ] |
| DHL | dhl.hu, dhl.com, dhl.de, dpdhl.com, dhl.co.uk | [ ] |
| Packeta | packeta.hu, packeta.com, packeta.cz, zasilkovna.cz | [ ] |
| NAV | nav.gov.hu | [ ] |
| Rendőrség | police.hu | [ ] |
| Ügyészség | ugyeszseg.hu | [ ] |
| Ügyfélkapu / DÁP | magyarorszag.hu, gov.hu, dap.gov.hu, ugyfelkapu.gov.hu | [ ] |
| Magyar Államkincstár | allamkincstar.gov.hu | [ ] |
| Útdíj / e-matrica | nemzetiutdij.hu, nemzetimobilfizetes.hu, hu-go.hu, ematrica.hu | [ ] |
| MVM | mvm.hu, mvmnext.hu | [ ] |
| Telekom | telekom.hu, telekom.com, telekom.de, t-mobile.com | [ ] |
| Yettel | yettel.hu, yettel.com, yettel.bg, yettel.rs | [ ] |
| One | one.hu, vodafone.hu | [ ] |
| OTP Bank | otpbank.hu, otpbank.com, otpbank.ro, otpbanka.hr, otpbanka.si, otpbanka.rs, otpdirekt.hu, otpalapkezelo.hu | [ ] |
| K&H | kh.hu | [ ] |
| Erste | erstebank.hu, erstegroup.com, erstebank.at, erstebank.hr, erstebank.rs | [ ] |
| MBH Bank | mbhbank.hu, mkb.hu, takarekbank.hu, budapestbank.hu | [ ] |
| Raiffeisen | raiffeisen.hu, raiffeisen.at, rbinternational.com, raiffeisen.ro | [ ] |
| CIB | cib.hu | [ ] |
| UniCredit | unicreditbank.hu, unicredit.it, unicreditgroup.eu, unicredit.eu | [ ] |
| SimplePay | simplepay.hu, simple.hu, otpmobil.hu | [ ] |
| Barion | barion.com | [ ] |
| Revolut | revolut.com, revolut.me, revolut.codes | [ ] |
| Jófogás | jofogas.hu | [ ] |
| Vatera | vatera.hu | [ ] |
| HardverApró | hardverapro.hu | [ ] |

When all rows are checked, remove the "STATUS: ... NOT verified" comment at the top of
`brands.yaml`, run `trawler pack check hu`, and run the tests.
