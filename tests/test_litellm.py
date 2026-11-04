"""Exercise template LLM configuration without cloud credentials or network calls."""

import ast
import importlib.util
import json
import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch


class LiteLLMTests(unittest.TestCase):
    def setUp(self):
        # Importing crew.py initializes cloud clients. Isolate its real factory
        # and resolver instead; only external constructors are replaced.
        source = Path(__file__).parents[1] / "src/latest_ai_development/crew.py"
        tree = ast.parse(source.read_text())
        factory = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_llm")
        crew = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        methods = [n for n in crew.body if isinstance(n, ast.FunctionDef)
                   and n.name in {"_get_generation_param", "_llm_for_agent"}]
        self.llm = Mock()
        self.secrets = Mock()
        self.secrets.get_secret.return_value = "test-key"
        namespace = dict(os=os, LLM=self.llm, secrets_manager=self.secrets,
                         Dict=dict, Any=object, instrument_llm_provider=Mock())
        self.namespace = namespace
        exec(compile(ast.Module(body=[factory, *methods], type_ignores=[]), str(source), "exec"), namespace)
        resolver = type("Resolver", (), {name: namespace[name] for name in
                        ("_llm_for_agent", "_get_generation_param")})
        self.resolver = resolver()
        self.resolver.provider = "LITELLM"
        self.settings = dict(model="anthropic/team-profile",
                             litellm_api_base="https://gateway.example/v1",
                             auth="TEAM_SECRET", temperature=0.2, top_p=0.8, max_tokens=512)
        self.resolver.AGENT_LLM_SETTINGS = {"analyst": self.settings}

    def test_gateway_uses_environment_provider_exact_alias_and_output_limit(self):
        with patch.dict(os.environ, {"TEAM_SECRET": "team/key"}, clear=True):
            self.resolver._llm_for_agent("analyst")
        self.secrets.get_secret.assert_called_once_with("team/key")
        self.llm.assert_called_once_with(
            model="anthropic/team-profile", api_key="test-key",
            api_base="https://gateway.example/v1", temperature=None, max_tokens=512)
        self.namespace["instrument_llm_provider"].assert_called_once_with("LITELLM")

    def test_missing_and_null_generation_parameters_ignore_environment_defaults(self):
        for explicit_null in (False, True):
            with self.subTest(explicit_null=explicit_null):
                for field in ("temperature", "top_p", "max_tokens"):
                    self.settings.pop(field, None)
                    if explicit_null:
                        self.settings[field] = None
                with patch.dict(os.environ, {"TEAM_SECRET": "team/key", "DEFAULT_TEMPERATURE": "0.99",
                                             "DEFAULT_TOP_P": "0.99", "DEFAULT_MAX_TOKENS": "37"}, clear=True):
                    self.resolver._llm_for_agent("analyst")
                self.assertIsNone(self.llm.call_args.kwargs["temperature"])
                self.assertIsNone(self.llm.call_args.kwargs["max_tokens"])
                self.assertNotIn("top_p", self.llm.call_args.kwargs)

    def test_only_output_limit_overrides_gateway_profile(self):
        self.settings.update(temperature=0, top_p=0, presence_penalty=0, frequency_penalty=0.2,
                             response_format={"type": "json_object"}, max_tokens=0)
        with patch.dict(os.environ, {"TEAM_SECRET": "team/key"}, clear=True):
            self.resolver._llm_for_agent("analyst")
        self.assertEqual(self.llm.call_args.kwargs["max_tokens"], 0)
        self.assertIsNone(self.llm.call_args.kwargs["temperature"])
        for field in ("top_p", "presence_penalty", "frequency_penalty", "response_format"):
            self.assertNotIn(field, self.llm.call_args.kwargs)


    def test_global_secret_fallbacks_are_used_when_profile_reference_is_unset(self):
        for auth in (None, "", "TEAM_SECRET"):
            for value in (None, ""):
                with self.subTest(auth=auth, value=value):
                    self.settings["auth"] = auth
                    env = {"API_KEY_SECRET": "generic/key", "LITELLM_API_KEY_SECRET": "proxy/key"}
                    if value is not None:
                        env["TEAM_SECRET"] = value
                    with patch.dict(os.environ, env, clear=True):
                        self.resolver._llm_for_agent("analyst")
                    self.secrets.get_secret.assert_called_with("generic/key")
        with patch.dict(os.environ, {"LITELLM_API_KEY_SECRET": "proxy/key"}, clear=True):
            self.resolver._llm_for_agent("analyst")
        self.secrets.get_secret.assert_called_with("proxy/key")

    def test_agents_resolve_their_own_profile_secret(self):
        self.settings["auth"] = "OpenAI_Provider_Demo_SECRET"
        self.resolver.AGENT_LLM_SETTINGS["reviewer"] = dict(self.settings, auth="Review_Gateway_SECRET")
        with patch.dict(os.environ, {"OpenAI_Provider_Demo_SECRET": "openai/key",
                                     "Review_Gateway_SECRET": "review/key",
                                     "API_KEY_SECRET": "wrong/key"}, clear=True):
            self.resolver._llm_for_agent("analyst")
            self.resolver._llm_for_agent("reviewer")
        self.assertEqual([call.args[0] for call in self.secrets.get_secret.call_args_list],
                         ["openai/key", "review/key"])

    def test_empty_profile_secret_does_not_use_global_secret(self):
        self.secrets.get_secret.return_value = ""
        with patch.dict(os.environ, {"TEAM_SECRET": "team/key", "API_KEY_SECRET": "wrong/key"}, clear=True):
            with self.assertRaisesRegex(ValueError, "not found or is empty"):
                self.resolver._llm_for_agent("analyst")
        self.secrets.get_secret.assert_called_once_with("team/key")
        self.llm.assert_not_called()

    def test_missing_credentials_fail_without_model_call(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, "auth"):
            self.resolver._llm_for_agent("analyst")
        self.llm.assert_not_called()

    def test_missing_endpoint_fails_without_model_call(self):
        self.settings.pop("litellm_api_base")
        with patch.dict(os.environ, {"TEAM_SECRET": "team/key"}, clear=True):
            with self.assertRaisesRegex(ValueError, "api_base"):
                self.resolver._llm_for_agent("analyst")
        self.llm.assert_not_called()

    def test_legacy_endpoint_field_is_supported(self):
        self.settings["api_base"] = self.settings.pop("litellm_api_base")
        with patch.dict(os.environ, {"TEAM_SECRET": "team/key"}, clear=True):
            self.resolver._llm_for_agent("analyst")
        self.assertEqual(self.llm.call_args.kwargs["api_base"], "https://gateway.example/v1")

    def test_non_gateway_agent_uses_global_provider(self):
        self.resolver.provider = "OLLAMA"
        self.resolver.AGENT_LLM_SETTINGS["local"] = dict(model="ollama/llama3.2")
        with patch.dict(os.environ, {}, clear=True):
            self.resolver._llm_for_agent("local")
        self.assertNotIn("custom_openai", self.llm.call_args.kwargs)
        self.secrets.get_secret.assert_not_called()

    def test_starter_agents_use_openai_when_selected_in_environment(self):
        source = Path(__file__).parents[1] / "src/latest_ai_development/crew.py"
        tree = ast.parse(source.read_text())
        crew = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        settings = next(n for n in crew.body if isinstance(n, ast.AnnAssign)
                        and isinstance(n.target, ast.Name) and n.target.id == "AGENT_LLM_SETTINGS")
        self.resolver.AGENT_LLM_SETTINGS = ast.literal_eval(settings.value)
        with patch.dict(os.environ, {"PROVIDER": "OPENAI", "API_KEY_SECRET": "openai/key"}, clear=True):
            self.resolver.provider = os.environ["PROVIDER"]
            for agent, cfg in self.resolver.AGENT_LLM_SETTINGS.items():
                self.assertNotIn("provider", cfg)
                self.resolver._llm_for_agent(agent)
                self.assertEqual(self.llm.call_args.kwargs["api_key"], "test-key")
                self.assertNotIn("custom_openai", self.llm.call_args.kwargs)
                self.assertEqual(self.llm.call_args.kwargs["model"], cfg["model"])
        self.assertEqual([call.args[0] for call in self.secrets.get_secret.call_args_list],
                         ["openai/key", "openai/key"])

    def test_environment_provider_wins_over_legacy_agent_setting(self):
        self.settings["provider"] = "LiteLLM"
        with patch.dict(os.environ, {"PROVIDER": "OPENAI", "API_KEY_SECRET": "openai/key"}, clear=True):
            self.resolver.provider = os.environ["PROVIDER"]
            self.resolver._llm_for_agent("analyst")
        self.assertNotIn("custom_openai", self.llm.call_args.kwargs)
        self.assertEqual(self.llm.call_args.kwargs["model"], self.settings["model"])
        self.secrets.get_secret.assert_called_once_with("openai/key")
        self.namespace["instrument_llm_provider"].assert_called_once_with("OPENAI")


    @unittest.skipUnless(importlib.util.find_spec("crewai"), "CrewAI is not installed")
    def test_real_crewai_sends_exact_alias_and_parameters_to_gateway(self):
        import httpx
        from crewai import LLM
        from openai import OpenAI

        self.namespace["LLM"] = LLM
        cases = [("team-profile", False, {}), ("OpenAI-Test-Model-9", False, {}),
                 ("team-profile", True, {}),
                 ("team-profile", False, dict(temperature=None, top_p=None, max_tokens=None)),
                 ("team-profile", False, dict(temperature=0, top_p=0, presence_penalty=0,
                                              frequency_penalty=0.2, response_format={"type": "json_object"}))]
        original = dict(self.settings)
        for alias, use_tool, overrides in cases:
            with self.subTest(alias=alias, use_tool=use_tool, overrides=overrides):
                self.settings.clear()
                self.settings.update(original, **overrides)
                self.settings["model"] = alias
                requests = []
                lookup = Mock(return_value="IN")

                def respond(request):
                    requests.append(request)
                    message = dict(role="assistant", content="Gateway response")
                    finish_reason = "stop"
                    if use_tool and len(requests) == 1:
                        message = dict(role="assistant", content=None, tool_calls=[dict(
                            id="lookup-1", type="function",
                            function=dict(name="lookup", arguments='{"country": "India"}'))])
                        finish_reason = "tool_calls"
                    return httpx.Response(200, json=dict(
                        id="test", object="chat.completion", created=0, model=alias,
                        choices=[dict(index=0, finish_reason=finish_reason, message=message)],
                        usage=dict(prompt_tokens=1, completion_tokens=1, total_tokens=2)))

                with patch.dict(os.environ, {"TEAM_SECRET": "team/key"}, clear=True):
                    llm = self.resolver._llm_for_agent("analyst")
                    self.assertEqual(llm.model, alias)
                    self.assertEqual(llm.api_base, self.settings["litellm_api_base"])
                    self.assertFalse(llm.custom_openai)
                    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
                        llm._client = OpenAI(api_key="test-key", base_url=self.settings["litellm_api_base"], http_client=client)
                        tools = [dict(type="function", function=dict(name="lookup", description="Look up a country code",
                                 parameters=dict(type="object", properties=dict(country=dict(type="string")), required=["country"])))]
                        if use_tool:
                            result = llm.call("Hello", tools=tools, available_functions={"lookup": lookup})
                            lookup.assert_called_once_with(country="India")
                        else:
                            result = llm.call("Hello")
                        self.assertEqual(result, "IN" if use_tool else "Gateway response")
                self.assertEqual(len(requests), 1)
                self.assertEqual(str(requests[0].url), "https://gateway.example/v1/chat/completions")
                body = json.loads(requests[0].content)
                if use_tool:
                    function = body["tools"][0]["function"]
                    self.assertEqual(function["name"], "lookup")
                    self.assertEqual(function["parameters"]["required"], ["country"])
                self.assertEqual(body["model"], alias)
                for field in ("temperature", "top_p", "presence_penalty", "frequency_penalty", "response_format"):
                    self.assertNotIn(field, body)
                if self.settings.get("max_tokens") is None:
                    self.assertNotIn("max_tokens", body)
                else:
                    self.assertEqual(body["max_tokens"], self.settings["max_tokens"])



if __name__ == "__main__":
    unittest.main()
