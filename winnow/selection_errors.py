"""Bounded diagnostics for target-person selection failures."""


class TargetEnrichmentError(RuntimeError):
    """A candidate could not be enriched for the requested person."""

    def __init__(self, asset_id: str, person_id: str, reason: str):
        if reason not in {
            "target_unavailable", "target_malformed", "target_ambiguous", "target_crop_unavailable",
        }:
            raise ValueError("Invalid target enrichment reason")
        self.asset_id = asset_id
        self.person_id = person_id
        self.reason = reason
        super().__init__(asset_id, person_id, reason)

    def __str__(self) -> str:
        return f"Target enrichment failed for {self.asset_id}/{self.person_id}: {self.reason}"


class SelectionReadError(RuntimeError):
    """No usable candidates remain after target enrichment failures."""

    def __init__(self, diagnostics: list[TargetEnrichmentError]):
        self.diagnostics = diagnostics
        super().__init__(diagnostics)

    def __str__(self) -> str:
        return "No usable candidates after target enrichment failures"
