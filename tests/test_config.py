from datetime import date
from pathlib import Path

import pytest

from grounded_weather_forecast.config import (
    ConfigError,
    config_fingerprint,
    load_config,
)

MINIMAL = """
[station]
db_path = "obs.db"
latitude = 34.28
longitude = -117.17
elevation_m = 1400.0

[forecasts]
db_path = "fx.sqlite"
"""

FULL = """
[station]
db_path = "obs.db"
timezone = "America/Los_Angeles"
latitude = 34.28
longitude = -117.17
elevation_m = 1400.0
immutable = true

[station.columns]
solarrad = "solar"

[station.units]
solar = "wm2"

[forecasts]
db_path = "fx.sqlite"
sources = ["open_meteo", "nws"]
max_forecast_age_hours = 6.0

[dataset]
dir = "mydata"
min_hour_coverage = 0.9

[qc.bounds]
solar = [0.0, 1500.0]

[qc.max_step]
temp = 4.0

[backfill.open_meteo]
models = ["gfs_seamless"]
start_date = 2024-06-01

[backtest]
initial_train_days = 60

[predict]
selection = "pinned"
[predict.methods]
"hourly.temp_c" = "gbm"

[reports]
dir = "out/reports"

[artifacts]
dir = "out/artifacts"
"""


def write(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


class TestIntervalExpectations:
    def test_monitoring_overrides_preserve_evaluation_identity(self, tmp_path):
        baseline = load_config(write(tmp_path, MINIMAL))
        config = load_config(
            write(
                tmp_path,
                MINIMAL + "\n[dashboard.interval_expectations]\n"
                '"hourly.temp_c.conformal_gew" = true\n'
                '"daily.temp_max_c.idr" = false\n'
                '"minutely.temp_c.minutely_anchor_tau_0.5h" = false\n',
            )
        )
        assert dict(config.interval_expectations) == {
            "hourly.temp_c.conformal_gew": True,
            "daily.temp_max_c.idr": False,
            "minutely.temp_c.minutely_anchor_tau_0.5h": False,
        }
        assert config_fingerprint(config) == config_fingerprint(baseline)

    @pytest.mark.parametrize(
        ("entry", "error"),
        [
            ('"hourly.temp_c" = true', "must be product.variable.method"),
            ('"weekly.temp_c.idr" = true', "must be product.variable.method"),
            ('"hourly..idr" = true', "must be product.variable.method"),
            ('"hourly.temp c.idr" = true', "must be product.variable.method"),
            ('"hourly.temp_c." = true', "must be product.variable.method"),
            ('"hourly.temp_c..idr" = true', "must be product.variable.method"),
            ('"hourly.temp_c.idr." = true', "must be product.variable.method"),
            ('"hourly.temp_c.idr..variant" = true', "must be product.variable.method"),
            ('"hourly.temp_c.idr" = "true"', "must be true or false"),
            ('"hourly.temp_c.idr" = 1', "must be true or false"),
        ],
    )
    def test_invalid_monitoring_overrides(self, tmp_path, entry, error):
        text = MINIMAL + f"\n[dashboard.interval_expectations]\n{entry}\n"
        with pytest.raises(ConfigError, match=error):
            load_config(write(tmp_path, text))

    @pytest.mark.parametrize(
        (
            "entry",
            "reason",
            "nested_keys",
            "repair",
            "expected_advice",
            "expected_prefix",
            "boolean_advice_count",
        ),
        [
            (
                '"hourly.temp_c.conformal_gew" = { enabled = true }',
                ".hourly.temp_c.conformal_gew has a table value",
                " with nested keys 'enabled'",
                None,
                'quote "hourly.temp_c.conformal_gew.enabled" and keep the value true.',
                "hourly.temp_c.conformal_gew",
                1,
            ),
            (
                '"minutely.temp_c.minutely_anchor_tau_0".5h = false',
                ".minutely.temp_c.minutely_anchor_tau_0 has a table value",
                " with nested keys '5h'",
                None,
                'quote "minutely.temp_c.minutely_anchor_tau_0.5h" and keep the value false.',
                "minutely.temp_c.minutely_anchor_tau_0",
                1,
            ),
            (
                '"hourly.temp_c".conformal_gew = true',
                " key 'hourly.temp_c' must be product.variable.method. Found a table",
                " with nested keys 'conformal_gew'",
                ("hourly.temp_c.conformal_gew", True),
                "If TOML split the key, use the quoted assignment below",
                None,
                1,
            ),
            (
                "hourly.temp_c.idr = true",
                " key 'hourly' must be product.variable.method. Found a table",
                " with nested keys 'temp_c'",
                ("hourly.temp_c.idr", True),
                "If TOML split the key, use the quoted assignment below",
                None,
                1,
            ),
            (
                r'hourly.temp_c."méthode😀\"\\tail\u007f" = true',
                " key 'hourly' must be product.variable.method. Found a table",
                " with nested keys 'temp_c'",
                ('hourly.temp_c.méthode😀"\\tail\x7f', True),
                "If TOML split the key, use the quoted assignment below",
                None,
                1,
            ),
            (
                '"hourly.temp_c" = { idr = true, conformal_gew = false }',
                " key 'hourly.temp_c' must be product.variable.method. Found a table",
                " with nested keys 'idr', 'conformal_gew'",
                None,
                "For each override you intend to keep, quote the full series key",
                None,
                0,
            ),
            (
                '"hourly.temp_c.idr".before = true\n"hourly.temp_c.idr".after = false',
                ".hourly.temp_c.idr has a table value",
                " with nested keys 'before', 'after'",
                None,
                "For each override you intend to keep, quote the full series key",
                None,
                0,
            ),
            (
                '"hourly.temp_c".idr = 1',
                " key 'hourly.temp_c' must be product.variable.method. Found a table",
                " with nested keys 'idr'",
                None,
                'To keep this override, write "hourly.temp_c.idr" with a Boolean value.',
                None,
                1,
            ),
            (
                '"hourly.temp_c" = { idr = 1 }',
                " key 'hourly.temp_c' must be product.variable.method. Found a table",
                " with nested keys 'idr'",
                None,
                'To keep this override, write "hourly.temp_c.idr" with a Boolean value.',
                None,
                1,
            ),
            (
                'hourly.temp_c.idr = false\nhourly.temp_c.invalid = "yes"',
                " key 'hourly' must be product.variable.method. Found a table",
                " with nested keys 'temp_c'",
                None,
                "For each override you intend to keep, quote the full series key",
                None,
                1,
            ),
            (
                '"minutely.temp_c.minutely_anchor_tau_0".5h = "false"',
                ".minutely.temp_c.minutely_anchor_tau_0 has a table value",
                " with nested keys '5h'",
                None,
                'quote "minutely.temp_c.minutely_anchor_tau_0.5h" and choose a Boolean value.',
                "minutely.temp_c.minutely_anchor_tau_0",
                2,
            ),
            (
                '"hourly.temp_c"."id r" = true',
                " key 'hourly.temp_c' must be product.variable.method. Found a table",
                " with nested keys 'id r'",
                None,
                "For each override you intend to keep, quote the full series key",
                None,
                0,
            ),
            (
                'hourly.temp_c."daily.temp_max_c.idr" = false',
                " key 'hourly' must be product.variable.method. Found a table",
                " with nested keys 'temp_c'",
                None,
                "For each override you intend to keep, quote the full series key",
                None,
                0,
            ),
        ],
        ids=[
            "inline-table",
            "unquoted-decimal-suffix",
            "unquoted-method",
            "unquoted-key",
            "escaped-unicode-key",
            "ambiguous-table",
            "branched-valid-parent",
            "non-boolean-split-key",
            "non-boolean-inline-table",
            "boolean-leaf-with-invalid-sibling",
            "non-boolean-valid-parent",
            "invalid-reconstructed-key",
            "nested-full-key",
        ],
    )
    def test_table_valued_override_reports_the_parsed_keys(
        self,
        tmp_path,
        entry,
        reason,
        nested_keys,
        repair,
        expected_advice,
        expected_prefix,
        boolean_advice_count,
    ):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, f"{section}{entry}\n"))
        details, newline, assignment = str(exc.value).partition("\n")
        assert details.startswith(
            f"[dashboard.interval_expectations]{reason}{nested_keys}. "
        )
        assert details.count("true or false") == boolean_advice_count
        assert details.count(expected_advice) == 1
        if expected_advice.startswith("To keep this override"):
            assert "If TOML split the key" not in details
            repaired = load_config(
                write(tmp_path, section + '"hourly.temp_c.idr" = false\n')
            )
            assert dict(repaired.interval_expectations) == {"hourly.temp_c.idr": False}
        if expected_prefix is None:
            assert "If you wrote a table for" not in details
        else:
            assert (
                f'If you wrote a table for "{expected_prefix}", replace it with true or false.'
                in details
            )
        assert "Remove the malformed entry or nested subtable" in details
        assert (
            "Put the corrected entries under [dashboard.interval_expectations]"
            in details
        )
        if repair is None:
            assert not newline
        else:
            assert newline == "\n"
            key, enabled = repair
            repaired = load_config(write(tmp_path, f"{section}{assignment}\n"))
            assert dict(repaired.interval_expectations) == {key: enabled}

    def test_already_valid_parent_gets_conditional_prose(self, tmp_path):
        text = (
            MINIMAL + "\n[dashboard.interval_expectations]\n"
            '"minutely.temp_c.minutely_anchor_tau_0".5h = false\n'
        )
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, text))
        message = str(exc.value)
        assert (
            'If TOML split the key, quote "minutely.temp_c.minutely_anchor_tau_0.5h" '
            "and keep the value false."
        ) in message
        assert (
            'If you wrote a table for "minutely.temp_c.minutely_anchor_tau_0", '
            "replace it with true or false."
        ) in message
        assert "\n" not in message

    @pytest.mark.parametrize(
        "entry",
        ['"hourly.temp_c.idr".a.b = true', "hourly.temp_c.idr.a.b = true"],
        ids=["quoted-prefix", "unquoted-prefix"],
    )
    def test_first_complete_prefix_gets_explicit_table_advice(self, tmp_path, entry):
        text = MINIMAL + f"\n[dashboard.interval_expectations]\n{entry}\n"
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, text))
        message = str(exc.value)
        assert (
            'If TOML split the key, quote "hourly.temp_c.idr.a.b" and keep the value true.'
        ) in message
        assert (
            'If you wrote a table for "hourly.temp_c.idr", replace it with true or false.'
        ) in message
        assert "\n" not in message

    def test_conflicted_deeper_prefix_keeps_first_prefix_advice(self, tmp_path):
        text = (
            MINIMAL + "\n[dashboard.interval_expectations]\n"
            'hourly.temp_c.idr.a.b = true\n"hourly.temp_c.idr.a" = false\n'
        )
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, text))
        message = str(exc.value)
        assert (
            'A table path can form the same series key "hourly.temp_c.idr.a".'
            in message
        )
        assert 'quote "hourly.temp_c.idr.a.b" and keep the value true.' in message
        assert (
            'If you wrote a table for "hourly.temp_c.idr", replace it with true or false.'
            in message
        )
        assert 'If you wrote a table for "hourly.temp_c.idr.a"' not in message
        assert "\n" not in message

    @pytest.mark.parametrize(
        ("other_entry", "prefix_available"),
        [
            ('"hourly.temp_c.idr.variant" = false', True),
            ("hourly.temp_c.idr.variant = false", False),
        ],
        ids=["quoted-leaf", "split-leaf-with-shared-prefix"],
    )
    def test_conflicted_leaf_offers_a_prefix_repair_only_if_available(
        self, tmp_path, other_entry, prefix_available
    ):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        entries = f'"hourly.temp_c.idr" = {{ variant = true }}\n{other_entry}\n'
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, section + entries))
        message = str(exc.value)
        assert message.count('Possible conflict for "hourly.temp_c.idr.variant".') == 1
        assert "A table path can form the same series key" not in message
        assert message.count(
            'If you wrote a table for "hourly.temp_c.idr", replace it with true or false.'
        ) == int(prefix_available)
        if not prefix_available:
            assert (
                'Other table paths at "hourly.temp_c.idr" are "hourly"."temp_c"."idr" (table).'
                in message
            )
            assert (
                'If you intended to set "hourly.temp_c.idr", add one quoted Boolean'
                in message
            )
        assert 'quote "hourly.temp_c.idr.variant" and keep the value' not in message
        assert "\n" not in message

        repaired = load_config(
            write(
                tmp_path,
                section
                + '"hourly.temp_c.idr" = true\n"hourly.temp_c.idr.variant" = false\n',
            )
        )
        assert dict(repaired.interval_expectations) == {
            "hourly.temp_c.idr": True,
            "hourly.temp_c.idr.variant": False,
        }

    @pytest.mark.parametrize(
        "first_entry",
        ["hourly.temp_c.idr.variant = true", "hourly.temp_c.idr = { variant = true }"],
        ids=["split-key", "inline-table"],
    )
    @pytest.mark.parametrize(
        ("existing", "existing_path"),
        [
            ('"hourly.temp_c.idr" = false', '"hourly.temp_c.idr"'),
            ('"hourly.temp_c".idr = false', '"hourly.temp_c"."idr"'),
        ],
        ids=["direct-existing-key", "nested-existing-key"],
    )
    def test_occupied_prefix_gets_conflict_and_safe_leaf_advice(
        self, tmp_path, first_entry, existing, existing_path
    ):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, f"{section}{first_entry}\n{existing}\n"))
        message = str(exc.value)
        assert (
            'A table path can form the same series key "hourly.temp_c.idr".' in message
        )
        assert '"hourly"."temp_c"."idr" (table)' in message
        assert f"{existing_path} (false)" in message
        assert 'If you wrote a table for "hourly.temp_c.idr", replace it' not in message
        assert 'quote "hourly.temp_c.idr.variant" and keep the value true.' in message
        assert "\n" not in message
        repaired = load_config(
            write(
                tmp_path,
                section
                + '"hourly.temp_c.idr.variant" = true\n"hourly.temp_c.idr" = false\n',
            )
        )
        assert dict(repaired.interval_expectations) == {
            "hourly.temp_c.idr.variant": True,
            "hourly.temp_c.idr": False,
        }

    @pytest.mark.parametrize(
        "entry",
        [
            "hourly.temp_c.conformal_gew = { enabled = true }",
            '"hourly.temp_c".conformal_gew = { enabled = true }',
            "hourly.temp_c.conformal_gew.enabled = true",
        ],
        ids=["unquoted", "partially-quoted", "nested-dotted-key"],
    )
    def test_valid_nested_prefix_gets_conditional_prose(self, tmp_path, entry):
        text = MINIMAL + f"\n[dashboard.interval_expectations]\n{entry}\n"
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, text))
        message = str(exc.value)
        assert (
            'If TOML split the key, quote "hourly.temp_c.conformal_gew.enabled" '
            "and keep the value true."
        ) in message
        assert (
            'If you wrote a table for "hourly.temp_c.conformal_gew", replace it with true or false.'
            in message
        )
        assert "\n" not in message

    @pytest.mark.parametrize(
        ("entry", "message", "repair", "expected"),
        [
            (
                '"daily.temp_max_c.idr" = {}',
                'If you intended to set "daily.temp_max_c.idr", replace the table with true or false.',
                '"daily.temp_max_c.idr" = false\n',
                {"daily.temp_max_c.idr": False},
            ),
            (
                '"hourly.temp_c" = {}',
                "key 'hourly.temp_c' must be product.variable.method",
                "",
                {},
            ),
        ],
        ids=["valid-key", "incomplete-key"],
    )
    def test_empty_table_explains_boolean_replacement(
        self, tmp_path, entry, message, repair, expected
    ):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, section + entry + "\n"))
        details = str(exc.value)
        assert message in details
        assert "Remove the empty table if you intended no override." in details
        assert "true or false" in details
        assert "Remove the malformed entry" not in details
        assert "split" not in details
        assert "\n" not in details
        assert (
            dict(load_config(write(tmp_path, section + repair)).interval_expectations)
            == expected
        )
        assert not load_config(write(tmp_path, section)).interval_expectations

    @pytest.mark.parametrize(
        ("entry", "source", "key", "prefix"),
        [
            (
                "hourly.temp_c.idr = {}",
                '"hourly"."temp_c"."idr"',
                "hourly.temp_c.idr",
                None,
            ),
            (
                '"hourly.temp_c.idr".variant = {}',
                '"hourly.temp_c.idr"."variant"',
                "hourly.temp_c.idr.variant",
                "hourly.temp_c.idr",
            ),
        ],
        ids=["dotted", "complete-prefix"],
    )
    def test_lone_nested_empty_table_names_available_repair_keys(
        self, tmp_path, entry, source, key, prefix
    ):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, section + entry + "\n"))
        message = str(exc.value)
        assert f"Remove the empty path {source} (table)." in message
        assert message.count("Remove any enclosing tables that become empty.") == 1
        assert message.count("Preserve sibling overrides.") == 1
        assert (
            f'If you intended to set "{key}", add one quoted Boolean assignment.'
            in message
        )
        assert "Other table paths at" not in message
        assert "\n" not in message
        assert not load_config(write(tmp_path, section)).interval_expectations
        repair = f'"{key}" = false\n'
        assert dict(
            load_config(write(tmp_path, section + repair)).interval_expectations
        ) == {
            key: False,
        }
        if prefix is None:
            assert "If you wrote a table for" not in message
        else:
            assert (
                f'If you wrote a table for "{prefix}", replace it with true or false.'
                in message
            )
            shorter_repair = f'"{prefix}" = true\n'
            assert dict(
                load_config(
                    write(tmp_path, section + shorter_repair)
                ).interval_expectations
            ) == {prefix: True}

    def test_nested_empty_table_names_blockers_for_each_repair_key(self, tmp_path):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        entries = (
            '"hourly.temp_c".idr.variant = {}\n'
            'hourly."temp_c.idr" = {}\n'
            "hourly.temp_c.idr.variant.child = 1\n"
        )
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, section + entries))
        message = str(exc.value)
        assert (
            'Remove the empty path "hourly.temp_c"."idr"."variant" (table)' in message
        )
        assert 'Remove the empty paths "hourly"."temp_c.idr" (table)' in message
        assert message.count("Remove any enclosing tables that become empty.") == 1
        assert message.count("Preserve sibling overrides.") == 1
        assert (
            'Other table paths at "hourly.temp_c.idr" are "hourly"."temp_c"."idr" (table).'
            in message
        )
        assert (
            'Other table paths at "hourly.temp_c.idr.variant" are '
            '"hourly"."temp_c"."idr"."variant" (table).'
        ) in message
        assert (
            message.count(
                '"hourly"."temp_c"."idr"."variant"."child" (non-Boolean value)'
            )
            == 1
        )
        assert "If you wrote a table for" not in message
        for key in ("hourly.temp_c.idr", "hourly.temp_c.idr.variant"):
            assert (
                f'If you intended to set "{key}", add one quoted Boolean assignment '
                "after resolving the listed paths."
            ) in message
            child = "hourly.temp_c.idr.variant.child"
            repair = f'"{key}" = false\n"{child}" = true\n'
            assert dict(
                load_config(write(tmp_path, section + repair)).interval_expectations
            ) == {key: False, child: True}

    @pytest.mark.parametrize(
        ("malformed", "occupied", "available", "advice"),
        [
            (
                '"hourly.temp_c".idr.variant = {}',
                "hourly.temp_c.idr.variant",
                "hourly.temp_c.idr",
                'If you wrote a table for "hourly.temp_c.idr", replace it with true or false.',
            ),
            (
                '"hourly.temp_c".idr.variant = {}',
                "hourly.temp_c.idr",
                "hourly.temp_c.idr.variant",
                'If you intended to set "hourly.temp_c.idr.variant", add one quoted Boolean assignment.',
            ),
            (
                '"hourly.temp_c".idr.extra.variant = {}',
                "hourly.temp_c.idr.extra",
                "hourly.temp_c.idr.extra.variant",
                'If you intended to set "hourly.temp_c.idr.extra.variant", add one quoted Boolean assignment.',
            ),
        ],
        ids=["full-key-conflict", "prefix-conflict", "intermediate-key-conflict"],
    )
    def test_nested_empty_table_still_names_the_available_key(
        self, tmp_path, malformed, occupied, available, advice
    ):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        existing = f'"{occupied}" = true\n"daily.temp_max_c.idr" = false\n'
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, f"{section}{malformed}\n{existing}"))
        message = str(exc.value)
        assert (
            message.count(f'A table path can form the same series key "{occupied}".')
            == 1
        )
        assert f'If you intended to set "{occupied}"' not in message
        assert f'If you wrote a table for "{occupied}"' not in message
        assert advice in message
        assert (
            message.count("Preserve the values of nonconflicting Boolean overrides.")
            == 1
        )
        assert "\n" not in message
        result = load_config(
            write(tmp_path, section + existing + f'"{available}" = false\n')
        )
        assert dict(result.interval_expectations) == {
            occupied: True,
            available: False,
            "daily.temp_max_c.idr": False,
        }

    def test_duplicate_empty_leaves_and_prefix_alias_share_cleanup_advice(
        self, tmp_path
    ):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        entries = (
            '"hourly.temp_c".idr.variant = {}\n'
            "hourly.temp_c.idr.variant = {}\n"
            'hourly."temp_c.idr" = {}\n'
            "hourly.temp_c.sibling = false\n"
        )
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, section + entries))
        message = str(exc.value)
        assert message.count("enclosing tables that become empty.") == 1
        assert (
            'Empty paths are "hourly.temp_c"."idr"."variant" (table), '
            '"hourly"."temp_c"."idr"."variant" (table). Remove the listed empty paths.'
        ) in message
        assert 'Remove the empty paths "hourly"."temp_c.idr" (table).' in message
        assert (
            'Other table paths at "hourly.temp_c.idr" are "hourly"."temp_c"."idr" (table).'
            in message
        )
        assert (
            message.count("Preserve the values of nonconflicting Boolean overrides.")
            == 1
        )
        assert "Preserve sibling overrides." not in message
        for target in ("hourly.temp_c.idr", "hourly.temp_c.idr.variant"):
            assert (
                f'If you intended to set "{target}", add one quoted Boolean assignment'
                in message
            )

        repair = '"hourly.temp_c.idr" = true\n"hourly.temp_c.sibling" = false\n'
        repaired = load_config(write(tmp_path, section + repair))
        assert dict(repaired.interval_expectations) == {
            "hourly.temp_c.idr": True,
            "hourly.temp_c.sibling": False,
        }

    @pytest.mark.parametrize(
        ("entry", "key_error", "removal"),
        [
            (
                "hourly.temp_c = {}",
                "key 'hourly' must be product.variable.method",
                'Remove the empty path "hourly"."temp_c" (table).',
            ),
            (
                '"hourly.temp_c" = {}',
                "key 'hourly.temp_c' must be product.variable.method",
                "Remove the empty table if you intended no override.",
            ),
            (
                "[dashboard.interval_expectations.hourly.temp_c]",
                "key 'hourly' must be product.variable.method",
                'Remove the empty path "hourly"."temp_c" (table).',
            ),
        ],
        ids=["dotted", "quoted", "header"],
    )
    def test_incomplete_empty_path_explains_removal(
        self, tmp_path, entry, key_error, removal
    ):
        section = (
            MINIMAL
            + '\n[dashboard.interval_expectations]\n"hourly.temp_c.idr" = false\n'
        )
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, section + entry + "\n"))
        message = str(exc.value)
        assert key_error in message
        assert removal in message
        assert (
            "Remove any enclosing tables that become empty." in message
        ) == removal.startswith("Remove the empty path")
        assert "use a complete quoted product.variable.method key" in message
        assert "Other table paths at" not in message
        assert "If you intended to set" not in message
        assert "\n" not in message
        assert dict(load_config(write(tmp_path, section)).interval_expectations) == {
            "hourly.temp_c.idr": False,
        }

    @pytest.mark.parametrize(
        "sibling",
        ["hourly.temp_c.wind = 1", "hourly.temp_c.wind = {}"],
        ids=["non-boolean", "empty"],
    )
    def test_branched_empty_table_keeps_general_repair_advice(self, tmp_path, sibling):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        with pytest.raises(ConfigError) as exc:
            load_config(
                write(tmp_path, section + f"hourly.temp_c.idr = {{}}\n{sibling}\n")
            )
        message = str(exc.value)
        assert (
            "For each override you intend to keep, quote the full series key" in message
        )
        assert "If you intended to set" not in message
        assert "Remove the empty path" not in message
        if sibling.endswith("= 1"):
            assert '"hourly"."temp_c"."wind" (non-Boolean value)' in message

    @pytest.mark.parametrize(
        ("source", "malformed"),
        [
            (
                'dashboard.interval_expectations."daily.temp_max_c.idr" = true\n{}',
                "dashboard.interval_expectations.hourly.temp_c.idr = false",
            ),
            (
                '[dashboard]\ninterval_expectations."daily.temp_max_c.idr" = true\n{}',
                "interval_expectations.hourly.temp_c.idr = false",
            ),
            (
                '[dashboard.interval_expectations]\n"daily.temp_max_c.idr" = true\n{}',
                "[dashboard.interval_expectations.hourly.temp_c]\nidr = false",
            ),
            (
                '[dashboard.interval_expectations]\n"daily.temp_max_c.idr" = true\n{}',
                "hourly.temp_c.idr = false",
            ),
        ],
        ids=["file-root", "dashboard-table", "nested-header", "canonical-table"],
    )
    def test_repair_belongs_in_interval_expectations_section(
        self, tmp_path, source, malformed
    ):
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, source.format(malformed) + MINIMAL))
        details, newline, assignment = str(exc.value).partition("\n")
        assert "Remove the malformed entry or nested subtable" in details
        assert (
            "Put the corrected entries under [dashboard.interval_expectations]"
            in details
        )
        assert (
            "If adding that header, move any other interval overrides into it too"
            in details
        )
        assert newline == "\n"

        remaining = load_config(write(tmp_path, source.format("") + MINIMAL))
        assert dict(remaining.interval_expectations) == {"daily.temp_max_c.idr": True}
        repaired = load_config(
            write(
                tmp_path,
                MINIMAL + "\n[dashboard.interval_expectations]\n"
                f'"daily.temp_max_c.idr" = true\n{assignment}\n',
            )
        )
        assert dict(repaired.interval_expectations) == {
            "daily.temp_max_c.idr": True,
            "hourly.temp_c.idr": False,
        }

    @pytest.mark.parametrize(
        ("entries", "message"),
        [
            (
                'hourly.temp_c.idr = false\n"hourly.temp_c.idr" = true',
                'Possible conflict for "hourly.temp_c.idr"',
            ),
            (
                '"hourly.temp_c.idr" = true\nhourly.temp_c.idr = false',
                'Possible conflict for "hourly.temp_c.idr"',
            ),
            (
                'hourly.temp_c.idr = false\n"hourly.temp_c".idr = true',
                'Possible conflict for "hourly.temp_c.idr"',
            ),
            (
                '"hourly.temp_c".idr = true\nhourly.temp_c.idr = false',
                'Possible conflict for "hourly.temp_c.idr"',
            ),
            (
                'hourly.temp_c.idr.variant = true\n"hourly.temp_c.idr".variant = false',
                'Possible conflict for "hourly.temp_c.idr.variant"',
            ),
            (
                'hourly.temp_c.idr = false\n"hourly.temp_c" = { idr = true, conformal_gew = true }',
                'Possible conflict for "hourly.temp_c.idr"',
            ),
            (
                '"hourly.temp_c" = { idr = true, conformal_gew = true }\nhourly.temp_c.idr = false',
                'Possible conflict for "hourly.temp_c.idr"',
            ),
            (
                '"hourly.temp_c" = { idr = true, conformal_gew = true }\n"hourly.temp_c.idr" = false',
                'Possible conflict for "hourly.temp_c.idr"',
            ),
            (
                'hourly."temp_c.idr" = true\nhourly.temp_c.idr = false',
                'Possible conflict for "hourly.temp_c.idr". Multiple paths within one table',
            ),
        ],
        ids=[
            "existing-after",
            "existing-before",
            "split",
            "split-reversed",
            "valid-parent",
            "branched",
            "branched-first",
            "branched-and-direct",
            "same-table-aliases",
        ],
    )
    def test_conflicting_interval_repairs_name_the_series(
        self, tmp_path, entries, message
    ):
        with pytest.raises(ConfigError) as exc:
            load_config(
                write(
                    tmp_path,
                    MINIMAL + f"\n[dashboard.interval_expectations]\n{entries}\n",
                )
            )
        assert message in str(exc.value)
        assert (
            "If the entries target the same series, choose one Boolean value."
            in str(exc.value)
        )
        assert "\n" not in str(exc.value)

    @pytest.mark.parametrize(
        "entries",
        [
            'hourly.temp_c.idr = false\n"hourly.temp_c".idr = "true"',
            '"hourly.temp_c".idr = "true"\nhourly.temp_c.idr = false',
        ],
        ids=["boolean-first", "non-boolean-first"],
    )
    def test_nested_non_boolean_paths_take_part_in_conflicts(self, tmp_path, entries):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, f"{section}{entries}\n"))
        message = str(exc.value)
        assert 'Possible conflict for "hourly.temp_c.idr".' in message
        assert '"hourly.temp_c"."idr" (non-Boolean value)' in message
        assert '"hourly"."temp_c"."idr" (false)' in message
        assert "\n" not in message

    def test_conflict_advice_preserves_the_other_branches(self, tmp_path):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        entries = (
            "hourly.temp_c.idr = false\n"
            '"hourly.temp_c" = { idr = true, conformal_gew = true, another_idr = "false" }\n'
        )
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, section + entries))
        assert "quote the full series key" in str(exc.value)
        assert "Preserve the values of nonconflicting Boolean overrides." in str(
            exc.value
        )
        assert '"hourly.temp_c"."another_idr" (non-Boolean value)' in str(exc.value)
        assert (
            "Choose true or false for each non-Boolean override you intend to keep."
            in str(exc.value)
        )
        repaired = load_config(
            write(
                tmp_path,
                section
                + '"hourly.temp_c.idr" = false\n"hourly.temp_c.conformal_gew" = true\n'
                '"hourly.temp_c.another_idr" = false\n',
            )
        )
        assert dict(repaired.interval_expectations) == {
            "hourly.temp_c.idr": False,
            "hourly.temp_c.conformal_gew": True,
            "hourly.temp_c.another_idr": False,
        }

    @pytest.mark.parametrize(
        "other_entry",
        ["", '"hourly.temp_c.idr.a" = false\n'],
        ids=["only-table", "conflicting-leaf"],
    )
    def test_branched_table_advice_preserves_each_override(self, tmp_path, other_entry):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        with pytest.raises(ConfigError) as exc:
            load_config(
                write(
                    tmp_path,
                    section
                    + '"hourly.temp_c.idr" = { a = true, b = false }\n'
                    + other_entry,
                )
            )
        message = str(exc.value)
        assert "If you wrote a table" not in message
        assert ("Possible conflict" in message) == bool(other_entry)
        assert (
            "For each override you intend to keep, quote the full series key" in message
        )
        assert "\n" not in message

        selected_a = other_entry or '"hourly.temp_c.idr.a" = true\n'
        repaired = load_config(
            write(tmp_path, section + selected_a + '"hourly.temp_c.idr.b" = false\n')
        )
        assert dict(repaired.interval_expectations) == {
            "hourly.temp_c.idr.a": not bool(other_entry),
            "hourly.temp_c.idr.b": False,
        }

    @pytest.mark.parametrize(
        ("entry", "leaf_path"),
        [
            ('"hourly.temp_c.idr" = { a = "yes" }', '"hourly.temp_c.idr"."a"'),
            ("hourly.temp_c.idr.a = 1", '"hourly"."temp_c"."idr"."a"'),
        ],
        ids=["inline-table", "split-key"],
    )
    @pytest.mark.parametrize(
        "other_entry",
        ["", '"hourly.temp_c.idr.a" = false\n'],
        ids=["only-table", "conflicting-leaf"],
    )
    def test_non_boolean_leaf_gets_value_advice_in_both_cases(
        self, tmp_path, entry, leaf_path, other_entry
    ):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, section + entry + "\n" + other_entry))
        message = str(exc.value)
        assert f"{leaf_path} (non-Boolean value)" in message
        assert message.count("Choose true or false for each non-Boolean override") == 1
        assert (
            message.count(
                'If you wrote a table for "hourly.temp_c.idr", replace it with true or false.'
            )
            == 1
        )
        if not other_entry:
            assert 'quote "hourly.temp_c.idr.a" and choose a Boolean value.' in message
        assert 'quote "hourly.temp_c.idr.a" and keep the value' not in message
        assert ("Possible conflict" in message) == bool(other_entry)
        assert "\n" not in message

        repair = '"hourly.temp_c.idr" = true\n' + other_entry
        repaired = dict(
            load_config(write(tmp_path, section + repair)).interval_expectations
        )
        assert repaired == (
            {"hourly.temp_c.idr": True, "hourly.temp_c.idr.a": False}
            if other_entry
            else {"hourly.temp_c.idr": True}
        )

    def test_reports_each_collision_in_the_malformed_table(self, tmp_path):
        text = (
            MINIMAL
            + "\n[dashboard.interval_expectations]\n"
            + (
                'hourly."temp_c.idr" = true\n'
                "hourly.temp_c.idr = false\n"
                "hourly.temp_c.conformal_gew = true\n"
                '"hourly.temp_c.conformal_gew".variant = false\n'
            )
        )
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, text))
        message = str(exc.value)
        assert message.count('Possible conflict for "hourly.temp_c.idr".') == 1
        assert (
            message.count(
                'A table path can form the same series key "hourly.temp_c.conformal_gew".'
            )
            == 1
        )
        assert "\n" not in message

    def test_same_table_aliases_are_reported_with_a_cross_table_collision(
        self, tmp_path
    ):
        text = (
            MINIMAL
            + "\n[dashboard.interval_expectations]\n"
            + (
                'hourly."temp_c.idr" = true\n'
                "hourly.temp_c.idr = false\n"
                '"hourly.temp_c".idr = true\n'
            )
        )
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, text))
        message = str(exc.value)
        assert message.count('Possible conflict for "hourly.temp_c.idr".') == 1
        assert "Multiple paths within one table form this series key." in message
        assert "Paths in different entries form this key." in message
        for source in (
            '"hourly"."temp_c.idr" (true)',
            '"hourly"."temp_c"."idr" (false)',
            '"hourly.temp_c"."idr" (true)',
        ):
            assert source in message

    def test_each_non_boolean_value_is_linked_to_its_own_conflict(self, tmp_path):
        text = (
            MINIMAL
            + "\n[dashboard.interval_expectations]\n"
            + (
                "hourly.temp_c.idr = false\n"
                "hourly.temp_c.conformal_gew = true\n"
                '"hourly.temp_c" = { idr = "true", conformal_gew = 7 }\n'
            )
        )
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, text))
        message = str(exc.value)
        first, second = message.split(
            'Possible conflict for "hourly.temp_c.conformal_gew".'
        )
        assert 'Possible conflict for "hourly.temp_c.idr".' in first
        assert '"hourly.temp_c"."idr" (non-Boolean value)' in first
        assert '"hourly.temp_c"."conformal_gew" (non-Boolean value)' in second
        assert message.count("Choose true or false for each non-Boolean override") == 1

    @pytest.mark.parametrize("branched", [False, True], ids=["single-path", "branched"])
    @pytest.mark.parametrize(
        "reverse", [False, True], ids=["recovered-first", "table-first"]
    )
    @pytest.mark.parametrize(
        ("occupying_table", "table_path"),
        [
            ('"hourly.temp_c.idr".variant = true', '"hourly.temp_c.idr"'),
            ('"hourly.temp_c.idr" = { variant = true }', '"hourly.temp_c.idr"'),
            ('"hourly.temp_c".idr.variant = true', '"hourly.temp_c"."idr"'),
        ],
        ids=["split-key", "inline-table", "nested-table"],
    )
    def test_malformed_toml_path_blocks_assignment(
        self, tmp_path, branched, reverse, occupying_table, table_path
    ):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        recovered = "hourly.temp_c.idr = false"
        sibling = '"hourly.temp_c.conformal_gew" = true\n' if branched else ""
        if branched:
            recovered += "\nhourly.temp_c.conformal_gew = true"
        entries = [recovered, occupying_table]
        if reverse:
            entries.reverse()
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, section + "\n".join(entries)))
        message = str(exc.value)
        assert (
            message.count(
                'A table path can form the same series key "hourly.temp_c.idr".'
            )
            == 1
        )
        assert (
            "If the entries target the same series, choose one Boolean value."
            in message
        )
        table_kind = (
            "table occupying the quoted key"
            if table_path == '"hourly.temp_c.idr"'
            else "table"
        )
        assert message.count(f"{table_path} ({table_kind})") == 1
        assert message.count('"hourly"."temp_c"."idr" (false)') == 1
        assert "The separate entry" not in message
        assert "Other table paths at" not in message
        assert (
            'Before assigning a Boolean to "hourly.temp_c.idr", move any intended child overrides '
            "to their own quoted assignments and remove these table paths."
        ) in message
        assert (
            "If they target distinct series, keep a quoted Boolean assignment for each series."
            in message
        )
        assert "\n" not in message

        expected = {"hourly.temp_c.conformal_gew": True} if branched else {}
        same_series = load_config(
            write(tmp_path, section + sibling + '"hourly.temp_c.idr" = true\n')
        )
        assert dict(same_series.interval_expectations) == {
            **expected,
            "hourly.temp_c.idr": True,
        }
        distinct_series = load_config(
            write(
                tmp_path,
                section
                + sibling
                + '"hourly.temp_c.idr" = false\n"hourly.temp_c.idr.variant" = true\n',
            )
        )
        assert dict(distinct_series.interval_expectations) == {
            **expected,
            "hourly.temp_c.idr": False,
            "hourly.temp_c.idr.variant": True,
        }

    def test_nested_table_shares_a_recovered_key_with_a_sibling_path(self, tmp_path):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        with pytest.raises(ConfigError) as exc:
            load_config(
                write(
                    tmp_path,
                    section
                    + 'hourly."temp_c.idr" = false\nhourly.temp_c.idr.variant = true\n',
                )
            )
        message = str(exc.value)
        assert (
            'A table path can form the same series key "hourly.temp_c.idr".' in message
        )
        assert '"hourly"."temp_c"."idr" (table)' in message
        assert '"hourly"."temp_c.idr" (false)' in message
        assert "Multiple paths within one table form this series key." in message
        assert "\n" not in message

    def test_empty_table_at_occupied_key_gets_conflict_advice(self, tmp_path):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        with pytest.raises(ConfigError) as exc:
            load_config(
                write(
                    tmp_path,
                    section + '"hourly.temp_c.idr" = {}\nhourly.temp_c.idr = false\n',
                )
            )
        message = str(exc.value)
        assert '"hourly.temp_c.idr" (table)' in message
        assert '"hourly"."temp_c"."idr" (false)' in message
        assert "choose one Boolean value" in message
        assert "Replace the empty table with" not in message
        assert "\n" not in message

    @pytest.mark.parametrize(
        ("entries", "empty_paths", "shared_prefix", "same_entry"),
        [
            (
                'hourly.temp_c.idr = {}\n"hourly.temp_c.idr" = {}',
                '"hourly"."temp_c"."idr" (table), "hourly.temp_c.idr" (table)',
                "",
                False,
            ),
            (
                '"hourly.temp_c.idr" = {}\nhourly.temp_c.idr = {}',
                '"hourly.temp_c.idr" (table), "hourly"."temp_c"."idr" (table)',
                "",
                False,
            ),
            (
                'hourly."temp_c.idr" = {}\nhourly.temp_c.idr = {}\n"hourly.temp_c".idr.x = true',
                '"hourly"."temp_c.idr" (table), "hourly"."temp_c"."idr" (table)',
                '"hourly.temp_c"."idr" (table)',
                True,
            ),
            (
                '"hourly.temp_c" = { idr = {} }\nhourly."temp_c.idr" = {}\n'
                "hourly.temp_c.idr.x = true",
                '"hourly.temp_c"."idr" (table), "hourly"."temp_c.idr" (table)',
                '"hourly"."temp_c"."idr" (table)',
                False,
            ),
        ],
        ids=[
            "split-first",
            "quoted-first",
            "same-entry-with-separate-prefix",
            "inline-wrapper-with-separate-prefix",
        ],
    )
    def test_duplicate_empty_tables_can_be_removed_without_adding_an_override(
        self, tmp_path, entries, empty_paths, shared_prefix, same_entry
    ):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, f"{section}{entries}\n"))
        message = str(exc.value)
        assert (
            message.count(
                'Multiple empty tables form the same series key "hourly.temp_c.idr".'
            )
            == 1
        )
        assert f"Empty paths are {empty_paths}." in message
        assert (
            'If you intended to set "hourly.temp_c.idr", add one quoted Boolean'
            in message
        )
        assert "Remove the listed empty paths." in message
        assert message.count("Remove any enclosing tables that become empty.") == 1
        assert (
            message.count("Preserve the values of nonconflicting Boolean overrides.")
            == 1
        )
        if same_entry:
            assert "Multiple paths within one table form this series key." in message
        else:
            assert "Paths in different entries form this key." in message
        assert "Replace the empty table with" not in message
        assert "\n" not in message

        repair = ""
        expected = {}
        if shared_prefix:
            assert (
                f'Non-empty table paths at "hourly.temp_c.idr" are {shared_prefix}.'
                in message
            )
            assert (
                "move any intended child overrides to their own quoted assignments"
                in message
            )
            repair = '"hourly.temp_c.idr.x" = true\n'
            expected = {"hourly.temp_c.idr.x": True}
        else:
            assert "Other table paths at" not in message
            assert "Non-empty table paths at" not in message
            assert "move any intended child overrides" not in message
        assert (
            dict(load_config(write(tmp_path, section + repair)).interval_expectations)
            == expected
        )

    @pytest.mark.parametrize(
        "reverse", [False, True], ids=["empty-first", "literal-first"]
    )
    @pytest.mark.parametrize(
        "duplicate", [False, True], ids=["single-empty", "duplicate-empty"]
    )
    def test_empty_paths_warn_before_repair_at_occupied_literal_key(
        self, tmp_path, reverse, duplicate
    ):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        empty_entries = "hourly.temp_c.idr = {}\n"
        if duplicate:
            empty_entries += 'hourly."temp_c.idr" = {}\n'
        entries = [
            empty_entries + "hourly.temp_c.sibling = true\n",
            '"hourly.temp_c.idr" = { a = true }\n',
        ]
        if reverse:
            entries.reverse()
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, section + "".join(entries)))
        message = str(exc.value)
        assert (
            message.count('"hourly.temp_c.idr" (table occupying the quoted key)') == 1
        )
        assert "The separate entry" not in message
        assert '"hourly"."temp_c"."idr" (table)' in message
        assert 'Before assigning a Boolean to "hourly.temp_c.idr"' in message
        assert "Remove the listed empty paths." in message
        assert message.count("Remove any enclosing tables that become empty.") == 1
        assert (
            message.count("Preserve the values of nonconflicting Boolean overrides.")
            == 1
        )
        assert (
            'If you intended to set "hourly.temp_c.idr", add one quoted Boolean'
            in message
        )
        assert 'If you wrote a table for "hourly.temp_c.idr"' not in message
        if reverse:
            assert 'quote "hourly.temp_c.idr.a" and keep the value true.' in message
        assert "\n" not in message

        repair = '"hourly.temp_c.idr" = false\n"hourly.temp_c.idr.a" = true\n"hourly.temp_c.sibling" = true\n'
        repaired = load_config(write(tmp_path, section + repair))
        assert dict(repaired.interval_expectations) == {
            "hourly.temp_c.idr": False,
            "hourly.temp_c.idr.a": True,
            "hourly.temp_c.sibling": True,
        }

    @pytest.mark.parametrize(
        "other_table",
        ["", "hourly.temp_c.idr.b = false\n"],
        ids=["empty-alias", "empty-alias-and-table"],
    )
    def test_nested_prefix_replacement_names_all_blockers(self, tmp_path, other_table):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        entries = '"hourly.temp_c".idr.a = true\nhourly."temp_c.idr" = {}\n'
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, section + entries + other_table))
        message = str(exc.value)
        assert 'quote "hourly.temp_c.idr.a" and keep the value true.' in message
        assert 'Remove the empty paths "hourly"."temp_c.idr" (table)' in message
        assert (
            'If you intended to set "hourly.temp_c.idr", add one quoted Boolean'
            in message
        )
        assert "after resolving the listed paths" in message
        assert 'If you wrote a table for "hourly.temp_c.idr"' not in message
        assert "A table path can form the same series key" not in message

        repair = '"hourly.temp_c.idr" = true\n'
        expected = {"hourly.temp_c.idr": True}
        if other_table:
            assert (
                'Other table paths at "hourly.temp_c.idr" are "hourly"."temp_c"."idr" (table).'
                in message
            )
            assert "move any intended child overrides" in message
            repair += '"hourly.temp_c.idr.b" = false\n'
            expected["hourly.temp_c.idr.b"] = False
        else:
            assert "Other table paths at" not in message
        assert (
            dict(load_config(write(tmp_path, section + repair)).interval_expectations)
            == expected
        )

    def test_empty_conflict_names_the_nonempty_prefix_separately(self, tmp_path):
        text = (
            MINIMAL + "\n[dashboard.interval_expectations]\n"
            '"hourly.temp_c".idr.a = true\nhourly.temp_c.idr = {}\nhourly."temp_c.idr" = {}\n'
        )
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, text))
        message = str(exc.value)
        assert (
            'Empty paths are "hourly"."temp_c"."idr" (table), "hourly"."temp_c.idr" (table).'
            in message
        )
        assert (
            'Non-empty table paths at "hourly.temp_c.idr" are "hourly.temp_c"."idr" (table).'
            in message
        )
        assert "Other table paths at" not in message
        assert 'quote "hourly.temp_c.idr.a" and keep the value true.' in message

    def test_empty_conflict_reports_invalid_children_of_named_tables(self, tmp_path):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        entries = (
            'hourly.temp_c.idr = {}\nhourly."temp_c.idr" = {}\n'
            '"hourly.temp_c".idr.x = 1\n"hourly.temp_c"."idr.alt".x = 2\n'
        )
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, section + entries))
        message = str(exc.value)
        assert (
            'Non-empty table paths at "hourly.temp_c.idr" are "hourly.temp_c"."idr" (table).'
            in message
        )
        assert message.count('"hourly.temp_c"."idr"."x" (non-Boolean value)') == 1
        assert '"hourly.temp_c"."idr.alt"."x"' not in message
        assert "Choose true or false for each non-Boolean override" in message

        repaired = load_config(
            write(
                tmp_path,
                section
                + '"hourly.temp_c.idr.x" = true\n"hourly.temp_c.idr.alt.x" = false\n',
            )
        )
        assert dict(repaired.interval_expectations) == {
            "hourly.temp_c.idr.x": True,
            "hourly.temp_c.idr.alt.x": False,
        }

    def test_each_conflict_group_has_its_own_resolution(self, tmp_path):
        text = (
            MINIMAL + "\n[dashboard.interval_expectations]\n"
            'hourly.temp_c.other = true\n"hourly.temp_c.other" = false\n'
            'hourly.temp_c.idr = {}\nhourly."temp_c.idr" = {}\n"hourly.temp_c".idr = {}\n'
        )
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, text))
        message = str(exc.value)
        value_group, empty_group = message.split("Multiple empty tables")
        assert 'Possible conflict for "hourly.temp_c.other".' in value_group
        assert (
            "If the entries target the same series, choose one Boolean value."
            in value_group
        )
        assert "If the entries target the same series" not in empty_group
        assert "Multiple paths within one table form this series key." in empty_group
        assert "Paths in different entries form this key." in empty_group
        assert (
            'If you intended to set "hourly.temp_c.idr", add one quoted Boolean'
            in empty_group
        )

    @pytest.mark.parametrize(
        "reverse", [False, True], ids=["empty-first", "split-first"]
    )
    def test_empty_table_shares_prefix_with_distinct_override(self, tmp_path, reverse):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        entries = ['"hourly.temp_c.idr" = {}', "hourly.temp_c.idr.x = true"]
        if reverse:
            entries.reverse()
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, section + "\n".join(entries)))
        message = str(exc.value)
        assert "A table path can form the same series key" not in message
        assert 'If you wrote a table for "hourly.temp_c.idr"' not in message
        if reverse:
            assert 'quote "hourly.temp_c.idr.x" and keep the value true.' in message
        else:
            assert "Remove the empty table if you intended no override." in message
            assert (
                'Other table paths at "hourly.temp_c.idr" are "hourly"."temp_c"."idr" (table).'
                in message
            )
            assert "move any intended child overrides" in message
            assert (
                'If you intended to set "hourly.temp_c.idr", replace the empty table '
                "with true or false after resolving the listed paths."
            ) in message
        assert "\n" not in message

        child_only = load_config(
            write(tmp_path, section + '"hourly.temp_c.idr.x" = true\n')
        )
        assert dict(child_only.interval_expectations) == {"hourly.temp_c.idr.x": True}
        repaired = load_config(
            write(
                tmp_path,
                section + '"hourly.temp_c.idr" = false\n"hourly.temp_c.idr.x" = true\n',
            )
        )
        assert dict(repaired.interval_expectations) == {
            "hourly.temp_c.idr": False,
            "hourly.temp_c.idr.x": True,
        }

    @pytest.mark.parametrize(
        "reverse", [False, True], ids=["empty-first", "child-first"]
    )
    @pytest.mark.parametrize(
        ("entry", "source"),
        [
            ("hourly.temp_c.idr = {}", '"hourly"."temp_c"."idr"'),
            ('"hourly.temp_c.idr" = {}', '"hourly.temp_c.idr"'),
        ],
        ids=["dotted", "quoted"],
    )
    def test_empty_table_and_invalid_child_are_diagnosed_in_either_order(
        self, tmp_path, reverse, entry, source
    ):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        entries = [entry, '"hourly.temp_c".idr.a = 1']
        if reverse:
            entries.reverse()
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, section + "\n".join(entries)))
        message = str(exc.value)
        assert message.count('"hourly.temp_c"."idr"."a" (non-Boolean value)') == 1
        assert 'If you intended to set "hourly.temp_c.idr"' in message
        assert "after resolving the listed paths." in message
        if reverse:
            assert f"Remove the empty paths {source} (table)" in message
        else:
            assert (
                'Other table paths at "hourly.temp_c.idr" are "hourly.temp_c"."idr" (table).'
                in message
            )
            if source == '"hourly.temp_c.idr"':
                assert "Remove the empty table if you intended no override." in message
            else:
                assert f"Remove the empty path {source} (table)" in message
                assert "enclosing tables that become empty" in message
        assert "\n" not in message

        child = '"hourly.temp_c.idr.a" = false\n'
        without_parent = load_config(write(tmp_path, section + child))
        assert dict(without_parent.interval_expectations) == {
            "hourly.temp_c.idr.a": False
        }
        with_parent = load_config(
            write(tmp_path, section + child + '"hourly.temp_c.idr" = true\n')
        )
        assert dict(with_parent.interval_expectations) == {
            "hourly.temp_c.idr.a": False,
            "hourly.temp_c.idr": True,
        }

    @pytest.mark.parametrize(
        "reverse", [False, True], ids=["split-first", "partly-quoted-first"]
    )
    def test_shared_table_prefix_allows_distinct_repair_keys(self, tmp_path, reverse):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        entries = ["hourly.temp_c.idr.a = true\n", '"hourly.temp_c".idr.b = false\n']
        if reverse:
            entries.reverse()
        with pytest.raises(ConfigError) as exc:
            load_config(write(tmp_path, section + "".join(entries)))
        message = str(exc.value)
        assert "A table path can form the same series key" not in message
        assert "Possible conflict" not in message
        leaf, value = ("b", "false") if reverse else ("a", "true")
        child_advice = f'quote "hourly.temp_c.idr.{leaf}" and keep the value {value}.'
        assert child_advice in message
        assert message.index(child_advice) < message.index(
            'Other table paths at "hourly.temp_c.idr"'
        )
        assert 'Before assigning a Boolean to "hourly.temp_c.idr"' in message
        assert 'If you wrote a table for "hourly.temp_c.idr"' not in message
        assert "\n" not in message

        repaired = load_config(
            write(
                tmp_path,
                section
                + '"hourly.temp_c.idr.a" = true\n"hourly.temp_c.idr.b" = false\n',
            )
        )
        assert dict(repaired.interval_expectations) == {
            "hourly.temp_c.idr.a": True,
            "hourly.temp_c.idr.b": False,
        }

    def test_shared_prefix_value_error_is_reported_in_first_repair(self, tmp_path):
        section = MINIMAL + "\n[dashboard.interval_expectations]\n"
        invalid_entry = '"hourly.temp_c".idr.b = 1\n'
        path = write(tmp_path, section + "hourly.temp_c.idr.a = true\n" + invalid_entry)
        with pytest.raises(ConfigError) as exc:
            load_config(path)
        assert 'quote "hourly.temp_c.idr.a" and keep the value true.' in str(exc.value)
        assert (
            str(exc.value).count('"hourly.temp_c"."idr"."b" (non-Boolean value)') == 1
        )

        repaired = load_config(
            write(
                tmp_path,
                section
                + '"hourly.temp_c.idr.a" = true\n"hourly.temp_c.idr.b" = false\n',
            )
        )
        assert dict(repaired.interval_expectations) == {
            "hourly.temp_c.idr.a": True,
            "hourly.temp_c.idr.b": False,
        }

    def test_non_table_error_names_the_full_section(self, tmp_path):
        text = MINIMAL + "\n[dashboard]\ninterval_expectations = false\n"
        with pytest.raises(
            ConfigError, match=r"\[dashboard\.interval_expectations\] must be a table"
        ):
            load_config(write(tmp_path, text))


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("qc", "max_step"),
        ("qc", "flatline_minutes"),
        ("backfill", "open_meteo"),
        ("backfill", "dynamical"),
        ("precipitation", "orographic_prior"),
    ],
)
def test_nested_table_error_names_the_full_section(tmp_path, section, key):
    text = MINIMAL + f"\n[{section}]\n{key} = 5\n"
    with pytest.raises(ConfigError) as exc:
        load_config(write(tmp_path, text))
    assert str(exc.value) == f"[{section}.{key}] must be a table"


class TestMinimalConfig:
    def test_defaults(self, tmp_path):
        cfg = load_config(write(tmp_path, MINIMAL))
        assert cfg.station.db_path == Path("obs.db")
        assert cfg.station.timezone == "UTC"
        assert cfg.station.columns["outTemp"] == "temp"
        assert cfg.station.units["temp"] == "degF"
        assert cfg.forecasts.sources == ()
        assert cfg.forecasts.max_forecast_age_hours == 12.0
        assert cfg.forecasts.immutable is False
        assert cfg.dataset.dir == Path("data")
        assert cfg.dataset.pop_threshold_mm == 0.254
        assert cfg.dataset.precip_reset_fraction == 0.5
        assert cfg.provider_qc.enabled is True
        assert cfg.provider_qc.mad_k == 5.0
        assert cfg.provider_qc.min_sources == 4
        assert cfg.provider_qc.bounds["pressure_sea_hpa"] == (850.0, 1090.0)
        assert "pressure_sea_hpa" in cfg.provider_qc.cross_source_variables
        # precipitation is enrolled by default, floors mandatory (dry-day MAD=0)
        assert "precip_sum_mm" in cfg.provider_qc.cross_source_variables
        assert cfg.provider_qc.min_deviation["precip_sum_mm"] == 25.0
        assert cfg.provider_qc.min_deviation["precip_mm"] == 10.0
        assert cfg.qc.bounds["temp"] == (-40.0, 55.0)
        assert cfg.qc.max_step["temp"] == 5.0
        assert cfg.qc.flatline_minutes["temp"] == 180
        assert cfg.backfill.models == ()
        assert cfg.backfill.start_date is None
        assert cfg.backtest.initial_train_days == 90
        assert cfg.predict.selection == "skill_per_slice"
        assert cfg.predict.history_path == Path("data/predict_history.parquet")
        assert cfg.predict.minutely_tau_hours == 3.0
        assert dict(cfg.predict.quantile_recalibration) == {
            "hourly": "none",
            "daily": "none",
            "minutely": "none",
        }
        assert cfg.reports_dir == Path("reports")
        assert cfg.artifacts_dir == Path("artifacts")


class TestFullConfig:
    def test_overrides(self, tmp_path):
        cfg = load_config(write(tmp_path, FULL))
        assert cfg.station.immutable is True
        assert cfg.station.elevation_m == 1400.0
        assert cfg.station.columns["solarrad"] == "solar"
        assert cfg.station.columns["outTemp"] == "temp"  # defaults preserved
        assert cfg.station.units["solar"] == "wm2"
        assert cfg.forecasts.sources == ("open_meteo", "nws")
        assert cfg.dataset.dir == Path("mydata")
        assert cfg.dataset.min_hour_coverage == 0.9
        assert cfg.qc.bounds["solar"] == (0.0, 1500.0)
        assert cfg.qc.max_step["temp"] == 4.0
        assert cfg.backfill.models == ("gfs_seamless",)
        assert cfg.backfill.start_date == date(2024, 6, 1)
        assert cfg.backtest.initial_train_days == 60
        assert cfg.backtest.step_days == 7  # default preserved
        assert cfg.predict.selection == "pinned"
        assert cfg.predict.methods["hourly.temp_c"] == "gbm"
        assert cfg.reports_dir == Path("out/reports")


class TestErrors:
    def test_missing_file(self, tmp_path):
        with pytest.raises(ConfigError, match="cannot load"):
            load_config(tmp_path / "nope.toml")

    def test_invalid_toml(self, tmp_path):
        with pytest.raises(ConfigError, match="cannot load"):
            load_config(write(tmp_path, "[station\n"))

    def test_missing_required_key(self, tmp_path):
        with pytest.raises(ConfigError, match="missing required key 'db_path'"):
            load_config(write(tmp_path, "[station]\nlatitude=1.0\nlongitude=2.0\n"))

    def test_missing_elevation_rejected(self, tmp_path):
        text = MINIMAL.replace("elevation_m = 1400.0\n", "")
        with pytest.raises(ConfigError, match="missing required key 'elevation_m'"):
            load_config(write(tmp_path, text))

    def test_bad_precip_reset_fraction(self, tmp_path):
        text = MINIMAL + "\n[dataset]\nprecip_reset_fraction = 1.5\n"
        with pytest.raises(ConfigError, match="between 0 and 1"):
            load_config(write(tmp_path, text))

    def test_provider_qc_overrides(self, tmp_path):
        text = (
            MINIMAL
            + "\n[provider_qc]\nenabled = false\nmad_k = 3.0\n"
            + "[provider_qc.bounds]\npressure_sea_hpa = [900.0, 1050.0]\n"
        )
        cfg = load_config(write(tmp_path, text))
        assert cfg.provider_qc.enabled is False
        assert cfg.provider_qc.mad_k == 3.0
        assert cfg.provider_qc.bounds["pressure_sea_hpa"] == (900.0, 1050.0)
        # defaults for un-overridden variables are preserved
        assert cfg.provider_qc.bounds["temp_c"] == (-90.0, 60.0)

    def test_bad_number(self, tmp_path):
        text = MINIMAL.replace("latitude = 34.28", 'latitude = "north"')
        with pytest.raises(ConfigError, match="must be a number"):
            load_config(write(tmp_path, text))

    def test_bad_bounds(self, tmp_path):
        text = MINIMAL + "\n[qc.bounds]\ntemp = [1.0]\n"
        with pytest.raises(ConfigError, match="must be \\[low, high\\]"):
            load_config(write(tmp_path, text))

    def test_bad_sources(self, tmp_path):
        text = MINIMAL.replace(
            'db_path = "fx.sqlite"', 'db_path = "fx.sqlite"\nsources = [1, 2]'
        )
        with pytest.raises(ConfigError, match="list of strings"):
            load_config(write(tmp_path, text))

    def test_bad_columns_map(self, tmp_path):
        text = MINIMAL + "\n[station.columns]\noutTemp = 5\n"
        with pytest.raises(ConfigError, match="table of strings"):
            load_config(write(tmp_path, text))

    def test_start_date_string_accepted(self, tmp_path):
        text = (
            MINIMAL
            + '\n[backfill.open_meteo]\nmodels = []\nstart_date = "2024-01-02"\n'
        )
        cfg = load_config(write(tmp_path, text))
        assert cfg.backfill.start_date == date(2024, 1, 2)

    @pytest.mark.parametrize(
        "raw",
        ('"not-a-date"', "2024-01-02T03:04:05Z"),
    )
    def test_malformed_or_datetime_start_rejected(self, tmp_path, raw):
        text = MINIMAL + f"\n[backfill.open_meteo]\nstart_date = {raw}\n"
        with pytest.raises(ConfigError, match="start_date"):
            load_config(write(tmp_path, text))

    def test_duplicate_canonical_station_alias_rejected(self, tmp_path):
        text = MINIMAL + '\n[station.columns]\nsecond_temp = "temp"\n'
        with pytest.raises(ConfigError, match="multiple database columns"):
            load_config(write(tmp_path, text))

    def test_nonpositive_backtest_step_rejected(self, tmp_path):
        text = MINIMAL + "\n[backtest]\nstep_days = 0\n"
        with pytest.raises(ConfigError, match="positive integer"):
            load_config(write(tmp_path, text))

    def test_quantile_recalibration_string_routes_every_product(self, tmp_path):
        text = MINIMAL + '\n[predict]\nquantile_recalibration = "cqr"\n'
        cfg = load_config(write(tmp_path, text))
        assert dict(cfg.predict.quantile_recalibration) == {
            "hourly": "cqr",
            "daily": "cqr",
            "minutely": "cqr",
        }

    def test_quantile_recalibration_table_routes_per_product(self, tmp_path):
        text = (
            MINIMAL
            + '\n[predict.quantile_recalibration]\ndaily = "cqr"\nhourly = "none"\n'
        )
        cfg = load_config(write(tmp_path, text))
        assert cfg.predict.quantile_recalibration["daily"] == "cqr"
        assert cfg.predict.quantile_recalibration["hourly"] == "none"
        # an unlisted product defaults to raw quantiles
        assert cfg.predict.quantile_recalibration["minutely"] == "none"

    def test_quantile_recalibration_unknown_product_rejected(self, tmp_path):
        text = MINIMAL + '\n[predict.quantile_recalibration]\nweekly = "cqr"\n'
        with pytest.raises(ConfigError, match="unknown product"):
            load_config(write(tmp_path, text))

    def test_unknown_quantile_recalibration_rejected(self, tmp_path):
        text = MINIMAL + '\n[predict]\nquantile_recalibration = "isotonic"\n'
        with pytest.raises(ConfigError, match="must be one of"):
            load_config(write(tmp_path, text))

    def test_report_gap_threshold_default(self, tmp_path):
        cfg = load_config(write(tmp_path, MINIMAL))
        assert cfg.promotion.report_gap_threshold == 0.15

    def test_report_gap_threshold_parsed(self, tmp_path):
        text = MINIMAL + "\n[promotion]\nreport_gap_threshold = 0.3\n"
        cfg = load_config(write(tmp_path, text))
        assert cfg.promotion.report_gap_threshold == 0.3

    def test_nonpositive_report_gap_threshold_rejected(self, tmp_path):
        text = MINIMAL + "\n[promotion]\nreport_gap_threshold = 0\n"
        with pytest.raises(ConfigError, match="report_gap_threshold"):
            load_config(write(tmp_path, text))

    def test_promotion_gate_defaults(self, tmp_path):
        cfg = load_config(write(tmp_path, MINIMAL))
        assert cfg.promotion.mcs_bootstrap == 500
        assert cfg.promotion.mcs_block_length == 0
        assert dict(cfg.promotion.references) == {}
        assert dict(cfg.interval_expectations) == {}

    @pytest.mark.parametrize("alpha", [0.0, 1.0])
    def test_promotion_alpha_endpoints_rejected(self, tmp_path, alpha):
        text = MINIMAL + f"\n[promotion]\nalpha = {alpha}\n"
        with pytest.raises(ConfigError, match="strictly between 0 and 1"):
            load_config(write(tmp_path, text))

    @pytest.mark.parametrize("alpha", [0.001, 0.5, 0.999])
    def test_promotion_alpha_interior_values_accepted(self, tmp_path, alpha):
        text = MINIMAL + f"\n[promotion]\nalpha = {alpha}\n"
        assert load_config(write(tmp_path, text)).promotion.alpha == alpha

    def test_seq_mcs_rule_accepted(self, tmp_path):
        text = MINIMAL + '\n[promotion]\nrule = "seq_mcs"\n'
        cfg = load_config(write(tmp_path, text))
        assert cfg.promotion.rule == "seq_mcs"

    def test_unknown_promotion_rule_rejected(self, tmp_path):
        text = MINIMAL + '\n[promotion]\nrule = "argmin"\n'
        with pytest.raises(ConfigError, match="must be one of"):
            load_config(write(tmp_path, text))

    def test_promotion_references_parsed(self, tmp_path):
        text = (
            MINIMAL
            + "\n[promotion.references]\n"
            + 'pressure_sea_hpa = ["grounded_equal_weight", '
            + '"damped_grounded_equal_weight"]\n'
        )
        cfg = load_config(write(tmp_path, text))
        assert cfg.promotion.references["pressure_sea_hpa"] == (
            "grounded_equal_weight",
            "damped_grounded_equal_weight",
        )

    def test_empty_promotion_reference_list_rejected(self, tmp_path):
        text = MINIMAL + "\n[promotion.references]\npressure_sea_hpa = []\n"
        with pytest.raises(ConfigError, match="at least one"):
            load_config(write(tmp_path, text))

    def test_promotion_bootstrap_parsed(self, tmp_path):
        text = MINIMAL + "\n[promotion]\nmcs_bootstrap = 999\nmcs_block_length = 6\n"
        cfg = load_config(write(tmp_path, text))
        assert cfg.promotion.mcs_bootstrap == 999
        assert cfg.promotion.mcs_block_length == 6

    def test_forecast_exclusions_parsed(self, tmp_path):
        text = MINIMAL + 'exclude = ["weatherapi:dew_point_c", "weatherapi:pop"]\n'
        cfg = load_config(write(tmp_path, text))
        assert cfg.forecasts.exclude == (
            ("weatherapi", "dew_point_c"),
            ("weatherapi", "pop"),
        )

    def test_forecast_exclusion_without_colon_rejected(self, tmp_path):
        text = MINIMAL + 'exclude = ["weatherapi"]\n'
        with pytest.raises(ConfigError, match="source:variable"):
            load_config(write(tmp_path, text))

    def test_forecast_lead_caps_parsed(self, tmp_path):
        text = MINIMAL + "\n[forecasts.max_lead_hours]\nvisual_crossing = 336\n"
        cfg = load_config(write(tmp_path, text))
        assert cfg.forecasts.max_lead_hours["visual_crossing"] == 336.0

    def test_nonpositive_lead_cap_rejected(self, tmp_path):
        text = MINIMAL + "\n[forecasts.max_lead_hours]\nnws = -1\n"
        with pytest.raises(ConfigError, match="max_lead_hours.nws"):
            load_config(write(tmp_path, text))
