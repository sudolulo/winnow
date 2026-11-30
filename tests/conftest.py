"""Tests never contact services; invocation supplies isolated import-time paths."""

import sys
import types

import pytest
import requests


@pytest.fixture(autouse=True)
def no_live_requests(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Unmocked HTTP request in offline test")

    monkeypatch.setattr(requests.sessions.Session, "request", forbidden)


@pytest.fixture(autouse=True)
def no_real_insightface(monkeypatch):
    """Block model initialization and downloads without importing InsightFace."""
    def forbidden(*args, **kwargs):
        raise AssertionError("Unmocked InsightFace constructor in offline test")

    package = types.ModuleType("insightface")
    package.__path__ = []
    app = types.ModuleType("insightface.app")
    app.FaceAnalysis = forbidden
    package.app = app
    monkeypatch.setitem(sys.modules, "insightface", package)
    monkeypatch.setitem(sys.modules, "insightface.app", app)
