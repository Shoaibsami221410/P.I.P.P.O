import pytest
from app.conversation.chat import BaseLLMProvider, OpenAIProvider, GeminiProvider
from unittest.mock import patch, MagicMock

@patch("app.conversation.chat.openai.OpenAI")
@patch("app.conversation.chat.settings")
def test_openai_provider(mock_settings, mock_openai):
    mock_settings.OPENAI_API_KEY = "test_key"
    mock_settings.LLM_PROVIDER = "openai"
    
    mock_client = MagicMock()
    mock_openai.return_value = mock_client
    
    mock_response = MagicMock()
    mock_response.choices[0].message.content = "Hello, I am Nova!"
    mock_client.chat.completions.create.return_value = mock_response
    
    provider = OpenAIProvider()
    response = provider.generate_response("System prompt", [{"role": "user", "content": "Hi"}])
    
    assert response == "Hello, I am Nova!"
    mock_client.chat.completions.create.assert_called_once()

@patch("app.conversation.chat.genai.GenerativeModel")
@patch("app.conversation.chat.genai.configure")
@patch("app.conversation.chat.settings")
def test_gemini_provider(mock_settings, mock_configure, mock_gen_model):
    mock_settings.GEMINI_API_KEY = "test_key_gemini"
    mock_settings.LLM_PROVIDER = "gemini"
    
    mock_model_instance = MagicMock()
    mock_gen_model.return_value = mock_model_instance
    
    mock_response = MagicMock()
    mock_response.text = "Hello from Gemini!"
    mock_model_instance.generate_content.return_value = mock_response
    
    provider = GeminiProvider()
    response = provider.generate_response("System prompt", [{"role": "user", "content": "Hi"}])
    
    assert response == "Hello from Gemini!"
    mock_model_instance.generate_content.assert_called_once()
