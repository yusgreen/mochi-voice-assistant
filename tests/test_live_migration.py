"""Fase 0 de la migracion a Gemini Live.

1. Contrato de `agent._ejecutar_tool` (lo reutilizara el despachador de Live).
2. Conversion `llm.tools_to_gemini` de los 53 schemas de TOOL_REGISTRY.

No requiere `google-genai` instalado: el test que valida contra el SDK real
se salta automaticamente si el paquete no esta disponible.
"""
import copy
import json
import unittest
from unittest.mock import patch

import agent
import llm
from tools import TOOL_REGISTRY

try:  # pragma: no cover - depende del entorno
    from google.genai import types as genai_types

    _HAS_GENAI = True
except Exception:  # pragma: no cover
    genai_types = None
    _HAS_GENAI = False


def _tool(fn, sensitive=False):
    return {
        "fn": fn,
        "sensitive": sensitive,
        "schema": {"type": "object", "properties": {}},
    }


class EjecutarToolContractTests(unittest.TestCase):
    """Caracteriza el contrato actual antes de tocar nada."""

    def test_success_returns_tool_result(self):
        calls = []

        def fake_fn(**kwargs):
            calls.append(kwargs)
            return {"ok": True, "data": {"value": 42}, "error": None}

        with patch.dict(agent.TOOL_REGISTRY, {"fake_ok": _tool(fake_fn)}):
            res = agent._ejecutar_tool(
                {"name": "fake_ok", "arguments": json.dumps({"x": 1})}, None
            )

        self.assertTrue(res["ok"])
        self.assertEqual(res["data"], {"value": 42})
        self.assertEqual(calls, [{"x": 1}])

    def test_success_accepts_dict_arguments(self):
        def fake_fn(**kwargs):
            return {"ok": True, "data": kwargs, "error": None}

        with patch.dict(agent.TOOL_REGISTRY, {"fake_dict": _tool(fake_fn)}):
            res = agent._ejecutar_tool({"name": "fake_dict", "arguments": {"a": 2}}, None)

        self.assertTrue(res["ok"])
        self.assertEqual(res["data"], {"a": 2})

    def test_unknown_tool_is_rejected(self):
        res = agent._ejecutar_tool(
            {"name": "tool_que_no_existe", "arguments": "{}"}, None
        )

        self.assertFalse(res["ok"])
        self.assertIn("Tool desconocida", res["error"])
        self.assertIn("get_time", res["error"])  # enumera las validas

    def test_malformed_json_does_not_execute(self):
        calls = []

        def fake_fn(**kwargs):
            calls.append(kwargs)
            return {"ok": True, "data": None, "error": None}

        with patch.dict(agent.TOOL_REGISTRY, {"fake_json": _tool(fake_fn)}):
            res = agent._ejecutar_tool(
                {"name": "fake_json", "arguments": "{esto no es json"}, None
            )

        self.assertFalse(res["ok"])
        self.assertIn("JSON malformado", res["error"])
        self.assertEqual(calls, [])

    def test_sensitive_without_confirm_fn_is_denied(self):
        calls = []

        def fake_danger():
            calls.append(1)
            return {"ok": True, "data": None, "error": None}

        with patch.dict(
            agent.TOOL_REGISTRY, {"fake_peligrosa": _tool(fake_danger, sensitive=True)}
        ):
            res = agent._ejecutar_tool({"name": "fake_peligrosa", "arguments": "{}"}, None)

        self.assertFalse(res["ok"])
        self.assertIn("no disponible", res["error"])
        self.assertEqual(calls, [])

    def test_sensitive_cancelled_by_user(self):
        calls = []
        prompts = []

        def fake_danger():
            calls.append(1)
            return {"ok": True, "data": None, "error": None}

        def confirm(prompt):
            prompts.append(prompt)
            return False

        with patch.dict(
            agent.TOOL_REGISTRY, {"fake_peligrosa": _tool(fake_danger, sensitive=True)}
        ):
            res = agent._ejecutar_tool(
                {"name": "fake_peligrosa", "arguments": "{}"}, confirm
            )

        self.assertFalse(res["ok"])
        self.assertIn("cancelada", res["error"].lower())
        self.assertEqual(calls, [])
        self.assertEqual(len(prompts), 1)

    def test_sensitive_approved_executes(self):
        calls = []

        def fake_danger():
            calls.append(1)
            return {"ok": True, "data": "hecho", "error": None}

        with patch.dict(
            agent.TOOL_REGISTRY, {"fake_peligrosa": _tool(fake_danger, sensitive=True)}
        ):
            res = agent._ejecutar_tool(
                {"name": "fake_peligrosa", "arguments": "{}"}, lambda _p: True
            )

        self.assertTrue(res["ok"])
        self.assertEqual(calls, [1])

    def test_tool_exception_is_captured(self):
        def explosion():
            raise RuntimeError("boom")

        with patch.dict(agent.TOOL_REGISTRY, {"fake_boom": _tool(explosion)}):
            res = agent._ejecutar_tool({"name": "fake_boom", "arguments": "{}"}, None)

        self.assertFalse(res["ok"])
        self.assertIn("boom", res["error"])


class ToolsToGeminiTests(unittest.TestCase):
    """Conversion de schemas sin romper la cascada."""

    def setUp(self):
        self.decls = llm.tools_to_gemini(TOOL_REGISTRY)

    def test_one_declaration_per_tool(self):
        self.assertEqual(len(self.decls), len(TOOL_REGISTRY))
        self.assertEqual(
            {d["name"] for d in self.decls}, set(TOOL_REGISTRY)
        )

    def test_required_fields_present(self):
        for decl in self.decls:
            self.assertIsInstance(decl["name"], str)
            self.assertTrue(decl["name"])
            self.assertIsInstance(decl["description"], str)
            self.assertTrue(decl["description"])
            self.assertIsInstance(decl["parameters"], dict)
            self.assertEqual(decl["parameters"].get("type"), "OBJECT")

    def test_no_unsupported_keys_anywhere(self):
        forbidden = {
            "additionalProperties",
            "$schema",
            "$id",
            "$ref",
            "$defs",
            "definitions",
            "default",
            "oneOf",
            "const",
            "examples",
            "readOnly",
            "writeOnly",
        }

        def walk(node, path):
            if isinstance(node, dict):
                for key, value in node.items():
                    self.assertNotIn(key, forbidden, f"{path}.{key} no soportado")
                    if key == "properties" and isinstance(value, dict):
                        for prop_name, prop_schema in value.items():
                            walk(prop_schema, f"{path}.{prop_name}")
                    else:
                        walk(value, f"{path}.{key}")
            elif isinstance(node, list):
                for idx, value in enumerate(node):
                    walk(value, f"{path}[{idx}]")

        for decl in self.decls:
            walk(decl["parameters"], decl["name"])

    def test_all_types_are_gemini_enums(self):
        allowed = {"OBJECT", "STRING", "ARRAY", "NUMBER", "INTEGER", "BOOLEAN"}

        def walk(node, path):
            if isinstance(node, dict):
                if "type" in node:
                    self.assertIn(node["type"], allowed, f"{path} tipo invalido")
                elif "anyOf" not in node:
                    self.fail(f"{path} sin type ni anyOf")
                for key, value in node.items():
                    if key == "properties" and isinstance(value, dict):
                        for prop_name, prop_schema in value.items():
                            walk(prop_schema, f"{path}.{prop_name}")
                    elif key == "required":
                        continue
                    else:
                        walk(value, f"{path}.{key}")
            elif isinstance(node, list):
                for idx, value in enumerate(node):
                    walk(value, f"{path}[{idx}]")

        for decl in self.decls:
            walk(decl["parameters"], decl["name"])

    def test_registry_is_not_mutated(self):
        before = copy.deepcopy(TOOL_REGISTRY)
        llm.tools_to_gemini(TOOL_REGISTRY)
        self.assertEqual(TOOL_REGISTRY, before)

        # La cascada sigue recibiendo el schema original sin tocar.
        openai_decls = llm.tools_to_openai(TOOL_REGISTRY)
        self.assertEqual(len(openai_decls), len(TOOL_REGISTRY))
        original = TOOL_REGISTRY["open_app"]["schema"]
        converted = next(
            d for d in openai_decls if d["function"]["name"] == "open_app"
        )["function"]["parameters"]
        self.assertEqual(converted, original)

    def test_sanitizer_handles_hostile_schema(self):
        hostile = {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "additionalProperties": False,
            "default": {"a": 1},
            "properties": {
                "file": {
                    "type": "string",
                    "format": "uri",  # no soportado -> se descarta
                    "default": "x",
                },
                "mode": {"oneOf": [{"type": "string"}, {"type": "string"}]},
                "mixed": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
                "maybe": {"type": ["string", "null"]},
                "count": {"type": "integer", "enum": [1, 2]},
            },
            "required": ["file", "no_existe"],
        }

        cleaned = llm.sanitize_gemini_schema(hostile)
        props = cleaned["properties"]

        self.assertNotIn("$schema", cleaned)
        self.assertNotIn("additionalProperties", cleaned)
        self.assertNotIn("default", cleaned)
        self.assertEqual(cleaned["required"], ["file"])
        self.assertNotIn("format", props["file"])
        self.assertNotIn("default", props["file"])
        self.assertEqual(props["mode"]["type"], "STRING")
        self.assertNotIn("oneOf", props["mode"])
        self.assertIn("anyOf", props["mixed"])
        self.assertEqual(props["maybe"]["type"], "STRING")
        self.assertTrue(props["maybe"]["nullable"])
        self.assertEqual(props["count"]["type"], "INTEGER")
        self.assertEqual(props["count"]["enum"], ["1", "2"])

    def test_sanitizer_does_not_mutate_input(self):
        schema = {
            "type": "object",
            "properties": {
                "a": {"type": "string", "default": "x", "additionalProperties": False}
            },
            "additionalProperties": False,
        }
        snapshot = copy.deepcopy(schema)
        llm.sanitize_gemini_schema(schema)
        self.assertEqual(schema, snapshot)

    @unittest.skipUnless(_HAS_GENAI, "google-genai no instalado")
    def test_declarations_accepted_by_real_sdk(self):
        declarations = [
            genai_types.FunctionDeclaration(**decl) for decl in self.decls
        ]
        tool = genai_types.Tool(function_declarations=declarations)
        self.assertEqual(len(tool.function_declarations), len(TOOL_REGISTRY))


if __name__ == "__main__":
    unittest.main()
