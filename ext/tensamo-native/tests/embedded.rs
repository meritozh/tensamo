//! Opt-in live Metal test. Set TENSAMO_TEST_WAV to an English speech recording.
use serde_json::{Value, json};
use std::time::Duration;
use tensamo_native::{EngineStartConfig, Engines};

#[tokio::test]
#[ignore = "requires cached Gemma 4 E4B and Cohere Nano checkpoints and TENSAMO_TEST_WAV"]
async fn cached_models() -> anyhow::Result<()> {
    let wav = std::fs::read(std::env::var("TENSAMO_TEST_WAV")?)?;
    let gemma = "unsloth/gemma-4-E4B-it-UD-MLX-4bit";
    let asr = "CohereLabs/cohere-transcribe-2.0-nano";
    let config = EngineStartConfig {
        model_id: gemma.into(),
        lazy_load: true,
        offline: true,
        download_source: "huggingface".into(),
        ..Default::default()
    };
    let start = Engines::start(config).map_err(anyhow::Error::msg)?;
    struct Cleanup;
    impl Drop for Cleanup {
        fn drop(&mut self) {
            Engines::shutdown(30000);
        }
    }
    let _cleanup = Cleanup;
    assert_eq!(start.pid, std::process::id());
    for _ in 0..300 {
        if Engines::status().phase != "loading" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let status = Engines::status();
    println!("{status:?}");
    assert_eq!(status.phase, "ready");
    for id in [gemma, asr] {
        assert!(status.registered_models.iter().any(|m| m == id));
    }
    let base = format!("http://127.0.0.1:{}", status.internal_port);
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(90))
        .build()?;
    let token = Engines::internal_token();
    for path in [
        "/health",
        "/metrics",
        "/v1/runtime/status",
        "/v1/runtime/models",
        "/v1/models",
    ] {
        let response = client.get(format!("{base}{path}")).send().await?;
        assert_eq!(response.status(), if path == "/health" { 200 } else { 401 });
        let response = client
            .get(format!("{base}{path}"))
            .bearer_auth(&token)
            .send()
            .await?
            .error_for_status()?;
        println!("{path}: {}", response.text().await?);
    }
    for (path, stream) in [
        ("chat/completions", false),
        ("chat/completions", true),
        ("messages", false),
        ("messages", true),
    ] {
        let response = client
            .post(format!("{base}/v1/{path}"))
            .header("x-api-key", &token)
            .json(&json!({
                "model":"tensamo/gemma-4-e4b-it-ud-mlx-4bit",
                "max_tokens":12,"temperature":0,"stream":stream,
                "messages":[{"role":"user","content":"What is 2 + 2? Reply with only the digit."}]
            }))
            .send()
            .await?;
        let status = response.status();
        let text = response.text().await?;
        println!("{path} {status} {text}");
        assert_eq!(status, 200);
        if stream {
            assert!(text.contains(if path == "messages" {
                "message_stop"
            } else {
                "[DONE]"
            }));
        } else {
            let value: Value = serde_json::from_str(&text)?;
            assert!(value["usage"].is_object());
            assert!(
                if path == "messages" {
                    &value["content"][0]["text"]
                } else {
                    &value["choices"][0]["message"]["content"]
                }
                .as_str()
                .is_some_and(|s| !s.is_empty())
            );
        }
    }
    let metrics = client
        .get(format!("{base}/metrics"))
        .bearer_auth(&token)
        .send()
        .await?
        .text()
        .await?;
    println!("{metrics}");
    assert!(metrics.contains("tensa_gemma4_requests_total 4"));
    let mut body = Vec::new();
    for (field, value) in [
        ("model", asr),
        ("language", "en"),
        ("response_format", "json"),
    ] {
        body.extend(
            format!(
                "--test\r\nContent-Disposition: form-data; name=\"{field}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend(b"--test\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n");
    body.extend(wav);
    body.extend(b"\r\n--test--\r\n");
    let response = client
        .post(format!("{base}/v1/audio/transcriptions"))
        .bearer_auth(&token)
        .header("Content-Type", "multipart/form-data; boundary=test")
        .body(body)
        .send()
        .await?;
    let status = response.status();
    let result: Value = response.json().await?;
    println!("ASR {status} {result}");
    assert_eq!(status, 200);
    assert!(result["text"].as_str().is_some_and(|s| !s.is_empty()));
    for action in ["unload", "load"] {
        client
            .post(format!("{base}/v1/runtime/models/{action}"))
            .bearer_auth(&token)
            .json(&json!({"modelId":asr}))
            .send()
            .await?
            .error_for_status()?;
    }
    let stopped = Engines::shutdown(15000);
    assert_eq!(stopped.phase, "stopped");
    assert_eq!(stopped.pid, 0);
    Ok(())
}
