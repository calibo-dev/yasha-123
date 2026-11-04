"""Verify provider instrumentation without exporting traces or loading secrets."""

import ast
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch


class ProviderTracingTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).parents[1] / "src/latest_ai_development/tracking.py"
        tree = ast.parse(source.read_text())
        names = {"_instrument_openinference_sdk", "_instrument_provider_openinference", "instrument_llm_provider"}
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        self.namespace = dict(logger=Mock(), _TRACING_INITIALIZED=True, get_tracing_backend=lambda: "LANGSMITH")
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), self.namespace)
        self.modules = {}
        for name in ("openinference", "openinference.instrumentation", "opentelemetry"):
            module = ModuleType(name)
            module.__path__ = []
            self.modules[name] = module
        self.tracer = object()
        trace = ModuleType("opentelemetry.trace")
        trace.get_tracer_provider = Mock(return_value=self.tracer)
        self.modules["opentelemetry.trace"] = trace
        self.modules["opentelemetry"].trace = trace
        self.instrumentors = {}
        for provider, class_name in (("openai", "OpenAIInstrumentor"), ("anthropic", "AnthropicInstrumentor"),
                                     ("google_genai", "GoogleGenAIInstrumentor")):
            module = ModuleType("openinference.instrumentation." + provider)
            instrumentor = Mock(is_instrumented_by_opentelemetry=False)
            instrumentor.instrument.side_effect = lambda instance=instrumentor, **kwargs: setattr(
                instance, "is_instrumented_by_opentelemetry", True)
            setattr(module, class_name, Mock(return_value=instrumentor, __name__=class_name))
            self.modules[module.__name__] = module
            self.instrumentors[provider] = instrumentor

    def test_mixed_provider_crews_instrument_actual_sdks_once(self):
        with patch.dict(sys.modules, self.modules):
            for provider in ("LITELLM", "OPENAI", "ANTHROPICAI", "GEMINIAI", "LITELLM"):
                self.namespace["instrument_llm_provider"](provider)
        for instrumentor in self.instrumentors.values():
            instrumentor.instrument.assert_called_once_with(tracer_provider=self.tracer)

    def test_inactive_langsmith_does_not_instrument_providers(self):
        for initialized, backend in ((False, "LANGSMITH"), (True, "CREWAI"), (True, "NONE")):
            with self.subTest(initialized=initialized, backend=backend), patch.dict(sys.modules, self.modules):
                self.namespace.update(_TRACING_INITIALIZED=initialized, get_tracing_backend=lambda: backend)
                self.namespace["instrument_llm_provider"]("LITELLM")
        for instrumentor in self.instrumentors.values():
            instrumentor.instrument.assert_not_called()


if __name__ == "__main__":
    unittest.main()
