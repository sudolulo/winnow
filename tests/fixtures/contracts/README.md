# People pagination contracts

Synthetic, source-derived data; NOT captured or live service responses.

Exact inspected tag: Immich **v3.4.2**. Canonical sources:
- https://github.com/immich-app/immich/blob/v3.4.2/server/src/services/person.service.ts — `PersonService.getAll`, `people` and `hasNextPage` response.
- https://github.com/immich-app/immich/blob/v3.4.2/server/src/dtos/person.dto.ts — `PersonSearchSchema`, page default 1, size default 500 / maximum 1000; `PersonResponseSchema` includes `isHidden`.

Derived from inspection of the upstream people-enumeration source. `people-pagination.json` is a compact consumer projection; tests expand its first row into 500 unique synthetic rows. Requests use page 1 then 2, size 500, with no shared/locked/other-user expansion. Legacy fixtures without `hasNextPage` characterize local compatibility, not a claim about any full upstream version interval.

Valid empty people/assets remain successful no-ops. Inaccessible, malformed or interrupted reads now fail visibly rather than allowing incomplete training selection. Asset error partial payloads are diagnostic only. Legacy array / assets.items payloads, observed raw counts, intentional 5000-asset cap and all-garbage-page termination remain characterized. Existing tracker formats and remote merge/replacement/reset transitions are unchanged. A source rollback does not undo a remote merge. No live compatibility was tested and this latest-tag evidence establishes no older-version support floor.

## Structured search and discovery

`structured-search.json` is synthetic, source-derived data, not a captured response. Exact tag v3.4.2 only; no compatibility interval is claimed. Sources: [search DTO](https://github.com/immich-app/immich/blob/v3.4.2/server/src/dtos/search.dto.ts), [search service](https://github.com/immich-app/immich/blob/v3.4.2/server/src/services/search.service.ts), [database predicates](https://github.com/immich-app/immich/blob/v3.4.2/server/src/utils/database.ts), [search repository](https://github.com/immich-app/immich/blob/v3.4.2/server/src/repositories/search.repository.ts), and [cursor codec](https://github.com/immich-app/immich/blob/v3.4.2/server/src/utils/search-cursor.ts) (`encodeSearchCursor`/`decodeSearchCursor`).
