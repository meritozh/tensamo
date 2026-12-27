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
    let post = |body: &Value| {
        client
            .post(&url)
            .bearer_auth(Engines::internal_token())
            .json(body)
            .send()
    };
    let mut tool = json!({
        "model":model, "temperature":0, "max_tokens":96, "enable_thinking":true,
        "messages":[{"role":"user","content":"Do not call tools. Reply with a Markdown fenced JSON code block containing {\"tags\":[\"cobalt\"]}."}],
        "tool_choice":"required",
        "tools":[{"type":"function","function":{"name":"submit","parameters":{
            "type":"object","properties":{"tags":{"type":"array","items":{"enum":["cobalt"]},"minItems":1,"maxItems":1}},
            "required":["tags"],"additionalProperties":false
        }}}]
    });
    for stream in [true, false] {
        for (request, forced) in [(&mut body, false), (&mut tool, true)] {
            request["stream"] = json!(stream);
            let response = post(request).await?;
            assert_eq!(response.status(), 200, "{}", response.text().await?);
            let (message, reason) = if stream {
                let raw = response.text().await?;
                let mut events: Vec<_> = raw
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .collect();
                assert_eq!(events.pop(), Some("[DONE]"), "{raw}");
                let chunks = events
                    .into_iter()
                    .map(serde_json::from_str)
                    .collect::<Result<Vec<Value>, _>>()?;
                assert_eq!(chunks.len(), 3, "{raw}");
                assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
                (
                    chunks[1]["choices"][0]["delta"].clone(),
                    chunks[2]["choices"][0]["finish_reason"].clone(),
                )
            } else {
                let result: Value = response.json().await?;
                let choice = &result["choices"][0];
                (choice["message"].clone(), choice["finish_reason"].clone())
            };
            if forced {
                assert_eq!(reason, "tool_calls");
                assert!(message["content"].as_str().unwrap_or_default().is_empty());
                let function = &message["tool_calls"][0]["function"];
                assert_eq!(function["name"], "submit");
                assert_eq!(
                    serde_json::from_str::<Value>(function["arguments"].as_str().unwrap())?,
                    json!({"tags":["cobalt"]})
                );
            } else {
                assert_eq!(reason, "stop");
                assert_eq!(
                    serde_json::from_str::<Value>(message["content"].as_str().unwrap())?,
                    json!({"answer":4})
                );
            }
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
        for stream in [false, true] {
            body["stream"] = json!(stream);
            let response = post(&body).await?;
            let code = response.status();
            let result: Value = response.json().await?;
            assert_eq!(code, expected, "{result}");
            assert!(result.get("choices").is_none());
            assert_eq!(result["error"]["type"], expected_err_type, "{result}");
        }
    }
    Ok(())
}
