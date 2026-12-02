# Linguistics room: monthly Field notes

The linguistics room has a small **Field notes** shelf for live research. It is a
manual, editor-approved list of five paper cards per month, not a feed and not a
second syllabus. Each card asks one question and offers one thing to try in under
five minutes; reading the paper is optional.

Nothing here is fetched automatically. The room only reads the `field_notes`
array in `webui/static/linguistics/content.json`, which a person edits by hand.

## Monthly human-checked process

The process comes from the field scan in the firstmate report
(`nlp-ling-field/report.md`):

1. **Gather 10-15 candidates.** Once a month, one editor checks official
   conference award/program pages, ACL Anthology volumes, journal issue pages,
   and society announcements. Do not treat awards or paper volume as the field's
   direction; rotate across computational and linguistics venues.
2. **Fill the five slots.** Aim for one language-model/grammar result, one
   low-resource or documentation result, one speech/phonetics result, one
   dataset/shared task, and one odd or surprising result.
3. **Verify the record.** A second human opens each chosen paper record and
   checks the exact title, authors and DOI, the paper's own licence, and the
   source link. Write the short question and the five-minute action by hand.
4. **Preview and approve.** The editor previews all five cards in the room at
   mobile and desktop widths. Only after the captain/editor approves the month
   are the cards published.
5. **Keep a ledger.** Retain the source URL, checked date, licence note,
   reviewer and approval date, so a stale or broken item can be removed next
   month.

Every card carries provenance: paper title, full author list, venue, link, DOI
when present, licence note, and the date it was checked. A card links out to the
source; it does not copy the abstract or the paper text. Never ingest a dataset
just because its paper is open access.

## Data shape

Add a month to the top-level `field_notes` array:

```json
{
  "month": "2026-12",
  "checked": "2026-12-01",
  "items": [
    {
      "title": "short card title",
      "area": "syntax",
      "question": "the question shown first",
      "hand": "one five-minute action, no account or paywalled tool",
      "paper": "exact paper title",
      "authors": "Full, Exact, Author, List",
      "url": "https://aclanthology.org/...",
      "doi": "10.18653/v1/...",
      "license": "CC BY 4.0 (ACL Anthology record terms)",
      "checked": "2026-12-01"
    }
  ]
}
```

`area` must be one of the twelve room area keys (`morphology`, `phonetics`,
`phonology`, `historical`, `syntax`, `semantics`, `pragmatics`, `typology`,
`sociolinguistics`, `psycholinguistics`, `writing-systems`, `computational`).
A month holds at most five cards. The room shows the newest month as cards and
keeps earlier months in a collapsed **Past months** list. Each card's optional
**Tried it** state lives in `localStorage` under
`nlp:linguistics:field-notes:tried:<month>:<index>`; there are no streaks and no
scores.

`tests/js/linguistics-room.test.js` validates every card: required fields,
`https`/ACL Anthology URLs, a known area key, at most five items per month, and
real dates for both the month and each card.
