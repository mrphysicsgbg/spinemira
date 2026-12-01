import os
from tempfile import NamedTemporaryFile
import yaml
from unittest import TestCase

from spinemira.pipelines.config import with_cli_config


class TestWithCliConfig(TestCase):
    def test_programmatic_kwargs_bypass_parsing(self):
        @with_cli_config()
        def pipeline(a: int = 1, b: str = "x"):
            return a, b

        self.assertEqual(pipeline(a=5, b="y"), (5, "y"))

    def test_yaml_supplies_required(self):
        cfg = {
            "foo": "foo foo",
            "bar": True,
        }

        with NamedTemporaryFile(mode="w", delete=False) as cfg_file:
            yaml.safe_dump(cfg, cfg_file)
            cfg_file.flush()

            @with_cli_config()
            def pipeline(foo: str, bar: bool):
                return foo, bar

            foo, bar = pipeline(argv=["--config", cfg_file.name])
            self.assertEqual(foo, "foo foo")
            self.assertEqual(bar, True)

    def test_yaml_and_cli_supplies_required(self):
        cfg = {
            "bar": "bar bar",
        }

        with NamedTemporaryFile(mode="w", delete=False) as cfg_file:
            yaml.safe_dump(cfg, cfg_file)
            cfg_file.flush()

            @with_cli_config()
            def pipeline(foo: str, bar: str):
                return foo, bar

            foo, bar = pipeline(argv=["--config", cfg_file.name, "--foo", "foo foo"])
            self.assertEqual(foo, "foo foo")
            self.assertEqual(bar, "bar bar")

    def test_bool_flags_cli(self):
        @with_cli_config()
        def pipeline(foo: bool = True):
            return foo

        foo = pipeline(argv=["--no-foo"])
        self.assertFalse(foo)

        foo = pipeline(argv=["--foo"])
        self.assertTrue(foo)

    def test_env(self):
        @with_cli_config(env_map={"foo": "FOO"})
        def pipeline(foo: str):
            return foo

        os.environ["FOO"] = "foo foo"

        foo = pipeline()
        self.assertEqual(foo, "foo foo")

    def test_numeric_cli_arguments(self):
        @with_cli_config()
        def pipeline(x: int, y: int | None = None, z: float | None = None):
            return x, y, z

        x, y, z = pipeline(argv=["--x", "3", "--y", "2", "--z", "1.5"])
        self.assertEqual((x, y, z), (3, 2, 1.5))
        self.assertIs(type(y), int)
        self.assertIs(type(z), float)
        self.assertEqual(pipeline(argv=["--x", "3"]), (3, None, None))
        with self.assertRaises(SystemExit):
            pipeline(argv=["--x", "3", "--y", "invalid"])
