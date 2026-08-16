import os

from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List, Dict, Any
from crewai import LLM
from latest_ai_development.secrets_manager import SecretsManager
from latest_ai_development.tracking import get_tracing_backend
from dotenv import load_dotenv

load_dotenv()

# If you want to run a snippet of code before or after the crew starts,
# you can use the @before_kickoff and @after_kickoff decorators
# https://docs.crewai.com/concepts/crews#example-crew-class-with-decorators

secrets_manager = SecretsManager()


def _bedrock_model_route(model_id: str) -> str:
    if model_id.startswith("bedrock/"):
        return model_id

    return f"bedrock/{model_id}"


def _bedrock_model_provider(model_id: str) -> str:
    normalized = model_id.removeprefix("bedrock/").lower()

    if normalized.startswith("arn:"):
        normalized = normalized.rsplit("/", 1)[-1]

    parts = normalized.split(".")
    if len(parts) > 1 and parts[0] in {
        "af","ap","apac","ca","eu","global","me","sa","us",
    }:
        return parts[1]

    return parts[0]


def _validate_bedrock_text_model(model_id: str) -> None:
    normalized = model_id.removeprefix("bedrock/").lower()
    non_text_markers = {
        "embed","rerank","stable-","nova-canvas","nova-reel",
    }

    if any(marker in normalized for marker in non_text_markers):
        raise ValueError(
            "AWS Bedrock modelId must refer to a text-generating model for this CrewAI crew. "
            f"Received '{model_id}'."
        )


def _bedrock_generation_kwargs(
    model_id: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> Dict[str, Any]:
    provider = _bedrock_model_provider(model_id)

    if provider == "anthropic":
        return {"max_tokens": max_tokens}

    if provider == "amazon":
        return {
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

    standard_text_providers = {
        "ai21",
        "cohere",
        "deepseek",
        "google",
        "meta",
        "minimax",
        "mistral",
        "moonshot",
        "moonshotai",
        "nvidia",
        "openai",
        "qwen",
        "twelvelabs",
        "writer",
        "zai",
    }
    if provider in standard_text_providers:
        return {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }

    raise ValueError(
        f"Unsupported AWS Bedrock model provider '{provider}' from modelId '{model_id}'."
    )


def build_llm(
    provider: str,
    model_name: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> LLM:
    """
    Factory function to build a CrewAI LLM instance.

    IMPORTANT FOR AI / FUTURE EDITS:
    - PROVIDER is a COMMON env var for the whole app
      (OPENAI / ANTHROPICAI /  AZUREAI / GEMINIAI / AWSBEDROCK / OLLAMA).
    - CLOUD_PROVIDER controls where secrets are loaded from (AWS / AZURE).
    - model_name is allowed to differ PER AGENT (read from env per agent).
    - temperature/top_p/max_tokens are HARD-CODED PER AGENT in this file
      (do NOT read these from env, per requirement).
    - For Azure OpenAI: model_name should typically be the AZURE DEPLOYMENT NAME.
    """

    provider = (provider or "OLLAMA").upper()

    # If PROVIDER=OPENAI, use OpenAI models (requires API key secret).
    # The secret is resolved through SecretsManager based on CLOUD_PROVIDER.
    if provider == "OPENAI":
        # Prefer a generic secret env var name. Fallback to OPENAI_API_KEY_SECRET for backward compatibility.
        api_key_secret = os.getenv("API_KEY_SECRET", os.getenv("OPENAI_API_KEY_SECRET"))

        api_key = secrets_manager.get_secret(api_key_secret) if api_key_secret else None

        if not api_key:
            raise ValueError(
                "PROVIDER is set to OPENAI but API_KEY_SECRET/OPENAI_API_KEY_SECRET is not set or secret not found."
            )

        if model_name and model_name.startswith("gpt-5"):
            return LLM(
                model=model_name,
                api_key=api_key,
                max_completion_tokens=max_tokens,
            )

        return LLM(
            model=model_name,
            api_key=api_key,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )

    # If PROVIDER=ANTHROPICAI, use Anthropic models (requires API key secret).
    # The secret is resolved through SecretsManager based on CLOUD_PROVIDER.
    if provider == "ANTHROPICAI":
        # Prefer a generic secret env var name. Fallback to ANTHROPICAI_API_KEY_SECRET for backward compatibility.
        api_key_secret = os.getenv("API_KEY_SECRET", os.getenv("ANTHROPICAI_API_KEY_SECRET"))
        api_key = secrets_manager.get_secret(api_key_secret) if api_key_secret else None

        if not api_key:
            raise ValueError(
                "PROVIDER is set to ANTHROPICAI but API_KEY_SECRET/ANTHROPICAI_API_KEY_SECRET is not set or secret not found."
            )

        os.environ["ANTHROPIC_API_KEY"] = api_key    # For crewai compatibility.
        return LLM(
            model=model_name or "anthropic/claude-sonnet-4-6",
            api_key=api_key,
            max_tokens=max_tokens,
        )
         
    # If PROVIDER=AZUREAI, use Azure OpenAI endpoint (requires API key secret + URL + version).
    # The secret can come from AWS Secrets Manager or Azure Key Vault based on CLOUD_PROVIDER.
    if provider == "AZUREAI":
        # Secret name is taken from env.
        api_key_secret = os.getenv("API_KEY_SECRET", os.getenv("AZUREAI_OPENAI_API_KEY_SECRET"))
        api_key = secrets_manager.get_secret(api_key_secret) if api_key_secret else None

        if not api_key:
            raise ValueError(
                "PROVIDER is set to AZUREAI but API_KEY_SECRET/AZUREAI_OPENAI_API_KEY_SECRET is not set or secret not found."
            )

        # Azure OpenAI endpoint information.
        # Keep these configurable via env, they are environment-specific).
        azureai_base_url = os.getenv("AZUREAI_OPENAI_URL", "https://ap-azureopenai.openai.azure.com/")
        azureai_api_version = os.getenv("AZUREAI_OPENAI_API_VERSION", "2024-12-01-preview")

        return LLM(
            provider="azureai",
            model=model_name or "gpt-4.1-mini",  # NOTE: This should be your Azure deployment name.
            base_url=azureai_base_url,
            api_key=api_key,
            api_version=azureai_api_version,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    # If PROVIDER=GEMINI, use Gemini endpoint (requires API key secret).
    # The secret is resolved through SecretsManager based on CLOUD_PROVIDER.
    if provider == "GEMINIAI":
        api_key_secret = os.getenv("API_KEY_SECRET", os.getenv("GEMINIAI_API_KEY_SECRET"))
        api_key = secrets_manager.get_secret(api_key_secret) if api_key_secret else None

        if not api_key:
            raise ValueError("PROVIDER is set to GEMINIAI but GEMINIAI_API_KEY_SECRET is not set or secret not found.")

        os.environ["GEMINI_API_KEY"] = api_key
        os.environ["GOOGLE_API_KEY"] = api_key
        # Use OpenAI configuration
        return LLM(
            model=model_name or "gemini/gemini-2.5-flash",
            api_key=api_key,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )

    # If PROVIDER=AWSBEDROCK, use Amazon Bedrock via LiteLLM.
    # The bearer token and model ID are supplied directly through environment variables.
    if provider == "AWSBEDROCK":
        cloud_provider = os.getenv("CLOUD_PROVIDER", "").upper()
        api_key = os.getenv("AWS_BEARER_TOKEN_BEDROCK")
        region_name = os.getenv("AWS_REGION")
        model_id = os.getenv("modelId")

        if cloud_provider != "AWS":
            raise ValueError(
                "PROVIDER is set to AWSBEDROCK but CLOUD_PROVIDER must be set to AWS."
            )

        if not api_key:
            raise ValueError(
                "PROVIDER is set to AWSBEDROCK but AWS_BEARER_TOKEN_BEDROCK is not set."
            )

        if not region_name:
            raise ValueError(
                "PROVIDER is set to AWSBEDROCK but AWS_REGION is not set."
            )

        if not model_id:
            raise ValueError(
                "PROVIDER is set to AWSBEDROCK but modelId is not set."
            )

        _validate_bedrock_text_model(model_id)

        os.environ["AWS_BEARER_TOKEN_BEDROCK"] = api_key
        os.environ["AWS_REGION"] = region_name

        bedrock_llm_kwargs = {
            "model": _bedrock_model_route(model_id),
            "api_key": api_key,
            "aws_region_name": region_name,
        }
        bedrock_llm_kwargs.update(
            _bedrock_generation_kwargs(
                model_id=model_id,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
            )
        )

        return LLM(**bedrock_llm_kwargs)

    # Default: Ollama configuration (no API key required).
    # If PROVIDER=OLLAMA or not set, use Ollama with a local or remote base URL.
    return LLM(
        model=model_name or "ollama/llama3.2",
        base_url=os.getenv("OLLAMA_BASE_URL"),
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )

@CrewBase
class LatestAiDevelopment():
    """LatestAiDevelopment crew"""

    agents: List[BaseAgent]
    tasks: List[Task]

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    
    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools

    # Code for defining your LLM(s) goes here.
    # LLM provider selection based on PROVIDER environment variable
    # Supported PROVIDER values in this file:
    # - PROVIDER=OPENAI  -> OpenAI API
    # - PROVIDER=ANTHROPICAI -> Anthropic API
    # - PROVIDER=AZUREAI   -> Azure OpenAI API
    # - PROVIDER=GEMINIAI  -> Gemini API
    # - PROVIDER=AWSBEDROCK -> Amazon Bedrock API
    # - PROVIDER=OLLAMA  -> Ollama (default)
    #
    # IMPORTANT FOR AI / FUTURE EDITS:
    # - PROVIDER is common (one env var for entire crew).
    # - MODEL is configured PER AGENT via env vars:
    #     RESEARCHER_MODEL_NAME, WRITER_MODEL_NAME, EDITOR_MODEL_NAME
    # - Generation params are HARD-CODED PER AGENT in this file:
    #     temperature/top_p/max_tokens

    provider = os.getenv("PROVIDER", "OLLAMA").upper()
    
    # -------------------------------------------------------------------------
    # Add proper comments to understand by llm
    # These values directly map to your requirement:
    #
    # Researcher:   temperature=0, top_p=0.3, max_tokens=1024
    # Reporting Analyst:    temperature=0.2, top_p=0.8, max_tokens=1500
    # -------------------------------------------------------------------------
    AGENT_LLM_SETTINGS: Dict[str, Dict[str, Any]] = {
        "researcher": {
            "model": "gpt-4.1-mini",
            "temperature": 0.1,
            "top_p": 0.3,
            "max_tokens": 4000,
        },
        "reporting_analyst": {
            "model": "gpt-4.1-mini",
            "temperature": 0.2,
            "top_p": 0.8,
            "max_tokens": 4000,
        }
    }

    def _get_generation_param(
        self,
        cfg: Dict[str, Any],
        key: str,
        env_key: str,
        default: Any,
        cast_type,
    ):
        """
        Resolve generation parameter with fallback priority:

        1. Agent config (AGENT_LLM_SETTINGS)
        2. Environment variable (.env)
        3. Hardcoded safe default
        """
        if key in cfg and cfg[key] is not None:
            return cast_type(cfg[key])

        env_value = os.getenv(env_key)
        if env_value is not None:
            return cast_type(env_value)

        return default

    def _llm_for_agent(self, agent_key: str) -> LLM:
        if agent_key not in self.AGENT_LLM_SETTINGS:
            raise ValueError(f"Unknown agent_key '{agent_key}' in AGENT_LLM_SETTINGS.")

        cfg = self.AGENT_LLM_SETTINGS[agent_key]

        model_name = cfg.get("model")

        temperature = self._get_generation_param(
            cfg, "temperature", "DEFAULT_TEMPERATURE", 0.1, float
        )
        top_p = self._get_generation_param(
            cfg, "top_p", "DEFAULT_TOP_P", 0.9, float
        )

        max_tokens = self._get_generation_param(
            cfg, "max_tokens", "DEFAULT_MAX_TOKENS", 1024, int
        )

        return build_llm(
            provider=self.provider,
            model_name=model_name,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )


    @agent
    def researcher(self) -> Agent:
        return Agent(
            config=self.agents_config['researcher'], # type: ignore[index]
            verbose=True,
            llm=self._llm_for_agent("researcher"),

        )

    @agent
    def reporting_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config['reporting_analyst'], # type: ignore[index]
            verbose=True,
            llm=self._llm_for_agent("reporting_analyst"),
        )

    # To learn more about structured task outputs,
    # task dependencies, and task callbacks, check out the documentation:
    # https://docs.crewai.com/concepts/tasks#overview-of-a-task
    @task
    def research_task(self) -> Task:
        return Task(
            config=self.tasks_config['research_task'], # type: ignore[index]
        )

    @task
    def reporting_task(self) -> Task:
        return Task(
            config=self.tasks_config['reporting_task'], # type: ignore[index]
            output_file='/data/report.md'
        )

    @crew
    def crew(self) -> Crew:
        """Creates the LatestAiDevelopment crew"""
        # To learn how to add knowledge sources to your crew, check out the documentation:
        # https://docs.crewai.com/concepts/knowledge#what-is-knowledge

        return Crew(
            agents=self.agents, # Automatically created by the @agent decorator
            tasks=self.tasks, # Automatically created by the @task decorator
            process=Process.sequential,
            verbose=True,
            tracing=get_tracing_backend() == "CREWAI",
            # process=Process.hierarchical, # In case you wanna use that instead https://docs.crewai.com/how-to/Hierarchical/
        )
