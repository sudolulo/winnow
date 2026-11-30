"""Pure instance-pair identity: normalization without endpoint conflation."""

import hashlib

import pytest


def test_bracketed_literals_and_zone_case_remain_distinct():
    from winnow.identity import instance_key

    assert instance_key("http://[v1.foo]", "http://f") != instance_key("http://v1.foo", "http://f")
    assert instance_key("http://[fe80::1%25ethA]", "http://f") != instance_key("http://[fe80::1%25etha]", "http://f")


def test_instance_key_pair_normalization():
    from winnow.identity import instance_key

    expected = "v1:" + hashlib.sha256(b'["http://immich.test:80/","https://frigate.test:443/base"]').hexdigest()
    assert instance_key("HTTP://IMMICH.TEST/", "https://FRIGATE.test/base///") == expected
    assert instance_key("http://immich.test:80", "https://frigate.test:443/base") == expected
    for immich, frigate in [
        ("https://immich.test", "https://frigate.test/base"),
        ("http://immich.test", "https://frigate.test/Base"),
        ("http://other.test", "https://frigate.test/base"),
        ("http://immich.test", "https://frigate.test/other"),
    ]:
        assert instance_key(immich, frigate) != expected
    assert instance_key("http://[::1]", "http://frigate.test") == instance_key(
        "http://[::1]:80/", "http://frigate.test:80/"
    )
    assert instance_key("http://i/a//b", "http://f") != instance_key("http://i/a/b", "http://f")
    assert instance_key("http://i/%61", "http://f") != instance_key("http://i/a", "http://f")


@pytest.mark.parametrize(
    "url",
    [
        "",
        "immich.test",
        "ftp://host",
        "http:///path",
        "http://host:bad",
        "http://host:70000",
        "http://u:p@host",
        "http://host?q=x",
        "http://host#x",
        "http://host?",
        "http://host#",
        "http://ho\nst",
        "http://host/a\tb",
        "\x00http://host",
        "http://host:0",
        "http://host:",
        "http://host name",
        "http://[::1]suffix",
    ],
)
def test_instance_key_rejects_ambiguous_urls(url):
    from winnow.identity import instance_key

    with pytest.raises(ValueError):
        instance_key(url, "http://frigate.test")
    with pytest.raises(ValueError):
        instance_key("http://immich.test", url)
