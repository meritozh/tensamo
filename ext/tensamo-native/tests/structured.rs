//! Opt-in HTTP acceptance test using a cached checkpoint on Metal.
use serde_json::{Value, json};
use std::time::Duration;
use tensamo_native::{EngineStartConfig, Engines};

#[tokio::test]
#[ignore = "requires a cached Gemma 4 or Qwen4 checkpoint and Metal"]
async fn structured_chat() -> anyhow::Result<()> {
    let model = std::env::var("TENSAMO_TEST_CHAT_MODEL")
        .unwrap_or_else(|_| "unsloth/gemma-4-E4B-it-UD-MLX-4bit".into());
    Engines::start(EngineStartConfig {
        model_id: model.clone(),
        lazy_load: true,
        offline: true,
        download_source: "huggingface".into(),
        ..Default::default()
    })
    .map_err(anyhow::Error::msg)?;
    struct Cleanup;
    impl Drop for Cleanup {
        fn drop(&mut self) {
            Engines::shutdown(30000);
        }
    }
    let _cleanup = Cleanup;
    for _ in 0..300 {
        if Engines::status().phase != "loading" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let status = Engines::status();
    assert_eq!(status.phase, "ready", "{status:?}");
    let url = format!(
        "http://127.0.0.1:{}/v1/chat/completions",
        status.internal_port
    );
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(120))
        .build()?;
    let mut body = json!({"model":model,"temperature":0,"max_tokens":96,
        "messages":[{"role":"user","content":"What is 2 + 2? Return a JSON object with integer field answer."}],
        "response_format":{"type":"json_schema","json_schema":{"name":"sum","strict":true,
        "schema":{"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"],"additionalProperties":false}}}});
    for stream in [true, false] {
        body["stream"] = json!(stream);
        let response = client
            .post(&url)
            .bearer_auth(Engines::internal_token())
            .json(&body)
            .send()
            .await?;
        let code = response.status();
        let result: Value = response.json().await?;
        if stream {
            assert_eq!(code, 400, "{result}");
            assert!(
                result["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("stream")
            );
        } else {
            assert_eq!(code, 200, "{result}");
            let raw = result["choices"][0]["message"]["content"].as_str().unwrap();
            assert_eq!(serde_json::from_str::<Value>(raw)?, json!({"answer":4}));
        }
    }
    for (format, max_tokens, expected, expected_err_type) in [
        (
            json!({"type":"unsupported"}),
            1,
            400,
            "invalid_request_error",
        ),
        (
            json!({"type":"json_schema","json_schema":{"name":"invalid","schema":{"type":"bad"}}}),
            16,
            400,
            "invalid_request_error",
        ),
        (
            body["response_format"].clone(),
            1,
            500,
            "invalid_model_output",
        ),
    ] {
        body["response_format"] = format;
        body["max_tokens"] = json!(max_tokens);
        let response = client
            .post(&url)
            .bearer_auth(Engines::internal_token())
            .json(&body)
            .send()
            .await?;
        let code = response.status();
        let result: Value = response.json().await?;
        assert_eq!(code, expected, "{result}");
        assert!(result.get("choices").is_none());
        assert_eq!(result["error"]["type"], expected_err_type, "{result}");
    }
    Ok(())
}
