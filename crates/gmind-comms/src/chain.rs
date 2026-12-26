//! What the chain of the live game tells about its characters. Anybody can ask a public node for it, without a key.

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::process::Stdio;
use sui_crypto::zklogin::ZkloginVerifier;
use sui_sdk_types::{Jwk, JwkId};
use tokio::io::AsyncWriteExt;

/// The node that gmind asks when `comms.toml` names no other one.
pub const NODE: &str = "https://graphql.testnet.sui.io/graphql";
/// The game's own package, and its register of all characters and structures.
const CORE: &str = "0x69391a9f041505d76bca1377f013a71c3330512925a2ba8b66585cd459a63c68";
const REGISTER: &str = "0x38c29224449f6ddac6ea6c0d0680ebb318c4c373daeb25d6847e9c366f0e2ac8";
/// The live server. The register has those of the test server as well.
const SERVER: &str = "stillness";
/// The parts of a character that say whose it is, in which tribe, and its name: the first 8 bytes of the BLAKE2b-256 of
/// `identity` and of `metadata`, in base64.
const IDENTITY: &str = "y/777LWLV3M=";
const METADATA: &str = "Y5Tpel+SSRs=";
/// A question may have 5,000 bytes, and each character takes about 60 of them.
const PER_QUESTION: usize = 50;
/// How long the node may take for an answer.
const ANSWERS_WITHIN_S: &str = "10";

/// What the chain says about a character.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Character {
    pub name: String,
    pub wallet: String,
    pub tribe: u64,
}

pub(crate) struct Chain<'a> {
    node: &'a str,
}

impl<'a> Chain<'a> {
    /// As this node tells it, which `comms.toml` can name.
    pub(crate) fn at(node: Option<&'a str>) -> Self {
        Self { node: node.unwrap_or(NODE) }
    }

    /// Asks the node by the program `curl`, as `gmind update` asks GitHub.
    async fn ask(&self, query: String, variables: Value) -> Result<Value> {
        let ask = async {
            let mut curl = tokio::process::Command::new("curl")
                .args(["--silent", "--show-error", "--fail", "--max-time", ANSWERS_WITHIN_S])
                .args(["--header", "content-type: application/json", "--data-binary", "@-", "--url", self.node])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .context("starting `curl`, which has to be installed")?;
            let question = json!({"query": query, "variables": variables}).to_string();
            curl.stdin.take().context("no way to `curl`")?.write_all(question.as_bytes()).await?;
            let out = curl.wait_with_output().await?;
            ensure!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr).trim());
            let mut answer: Value = serde_json::from_slice(&out.stdout).context("the answer is no JSON")?;
            match answer["data"].take() {
                Value::Null => bail!("{}", answer["errors"][0]["message"].as_str().unwrap_or("an answer without data")),
                data => Ok(data),
            }
        };
        ask.await.with_context(|| format!("asking the chain at {}", self.node))
    }

    /// What it says about those of these characters that it knows, by their numbers.
    pub(crate) async fn characters(&self, numbers: &[u64]) -> Result<BTreeMap<u64, Character>> {
        let mut characters = BTreeMap::new();
        for some in numbers.chunks(PER_QUESTION) {
            let key = |number: &u64| format!("{{parent:$r,name:{{type:$k,bcs:\"{}\"}}}}", key_of(*number));
            let keys: Vec<String> = some.iter().map(key).collect();
            let value = "value{...on MoveValue{json}}";
            let part = |key| format!("dynamicField(name:{{type:$c,bcs:\"{key}\"}}){{{value}}}");
            let parts = format!("identity:{} metadata:{}", part(IDENTITY), part(METADATA));
            let query = format!(
                "query($r:SuiAddress!,$k:String!,$c:String!){{multiGetDerivedObjects(keys:[{}]){{{parts}}}}}",
                keys.join(",")
            );
            let types = [format!("{CORE}::entity_key::EntityKey"), format!("{CORE}::entity::ComponentKey")];
            let told = self.ask(query, json!({"r": REGISTER, "k": types[0], "c": types[1]})).await?;
            let told = told["multiGetDerivedObjects"].as_array().filter(|told| told.len() == some.len());
            let told = some.iter().zip(told.context("the chain answers to another question")?);
            characters.extend(told.filter_map(|(number, told)| Some((*number, character(told)?))));
        }
        Ok(characters)
    }

    /// The public keys of the logins that sign for the game's wallets.
    pub(crate) async fn logins(&self) -> Result<ZkloginVerifier> {
        let query = "{object(address:\"0x7\"){dynamicFields(first:5){nodes{value{...on MoveValue{json}}}}}}";
        let told = self.ask(query.into(), json!({})).await?;
        let fields = told["object"]["dynamicFields"]["nodes"].as_array().context("the chain tells no logins")?;
        let mut logins = verifier();
        for login in fields.iter().filter_map(|field| field["value"]["json"]["active_jwks"].as_array()).flatten() {
            let id = serde_json::from_value::<JwkId>(login["jwk_id"].clone());
            if let (Ok(id), Ok(key)) = (id, serde_json::from_value::<Jwk>(login["jwk"].clone())) {
                logins.jwks_mut().insert(id, key);
            }
        }
        ensure!(!logins.jwks().is_empty(), "the chain tells no logins");
        Ok(logins)
    }
}

fn verifier() -> ZkloginVerifier {
    // The tests sign with a login that somebody made up for tests, and only this one takes it.
    if cfg!(test) { ZkloginVerifier::new_dev() } else { ZkloginVerifier::new_mainnet() }
}

/// A character's key in the register: its number and the server, in the chain's own encoding.
fn key_of(number: u64) -> String {
    let server = [&[SERVER.len() as u8], SERVER.as_bytes()].concat();
    STANDARD.encode([&number.to_le_bytes()[..], &server].concat())
}

fn character(told: &Value) -> Option<Character> {
    let part = |name: &str| &told[name]["value"]["json"]["inner"];
    let (identity, tribe) = (part("identity"), &part("identity")["tribe_id"]);
    let is_known = |sign: char| sign.is_ascii_alphanumeric() || " '-".contains(sign);
    let name = part("metadata")["name"].as_str()?.chars().take(40);
    Some(Character {
        // Other signs could make it look like something that gmind writes itself.
        name: name.map(|sign| if is_known(sign) { sign } else { '?' }).collect(),
        wallet: identity["owner"].as_str()?.to_owned(),
        tribe: tribe.as_u64().or_else(|| tribe.as_str()?.parse().ok())?,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::claim::tests::{login, wallet};
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
    use tokio::net::TcpListener;

    /// A node of the chain. Every character there has the wallet that the tests sign with.
    pub(crate) struct Node {
        pub url: String,
        pub state: Arc<Mutex<State>>,
    }

    #[derive(Default)]
    pub(crate) struct State {
        pub characters: BTreeMap<u64, Character>,
        /// It answers to nothing.
        pub is_silent: bool,
        has_refused: bool,
        /// The provider has new public keys for its logins.
        pub has_new_logins: bool,
        has_no_logins: bool,
        /// What it was asked for.
        pub asked: Vec<Asked>,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) enum Asked {
        Characters(Vec<u64>),
        Logins,
    }

    impl Node {
        pub async fn new() -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}/graphql", listener.local_addr().unwrap());
            let state = Arc::new(Mutex::new(State::default()));
            let told = Arc::clone(&state);
            tokio::spawn(async move {
                while let Ok((mut stream, _)) = listener.accept().await {
                    let mut reader = BufReader::new(&mut stream);
                    let mut length = 0;
                    loop {
                        let mut line = String::new();
                        reader.read_line(&mut line).await.unwrap();
                        let (name, value) = line.trim().split_once(": ").unwrap_or_default();
                        if name.eq_ignore_ascii_case("content-length") {
                            length = value.parse().unwrap();
                        }
                        if line.trim().is_empty() {
                            break;
                        }
                    }
                    // Somebody who looks for a relay that has stopped, and whose port the node has by now.
                    if length == 0 {
                        continue;
                    }
                    let mut question = vec![0; length];
                    reader.read_exact(&mut question).await.unwrap();
                    let answer = told.lock().unwrap().answer(&question);
                    let status = if answer.is_some() { "200 OK" } else { "503 Service Unavailable" };
                    let answer = answer.unwrap_or_default().to_string();
                    let head = format!("HTTP/1.1 {status}\r\ncontent-length: {}\r\n\r\n", answer.len());
                    stream.write_all(format!("{head}{answer}").as_bytes()).await.unwrap();
                }
            });
            Self { url, state }
        }

        /// Has a character with this number, of this name and in this tribe.
        pub fn has(&self, number: u64, name: &str, tribe: u64) {
            let character = Character { name: name.into(), wallet: wallet(), tribe };
            self.state.lock().unwrap().characters.insert(number, character);
        }

        /// Whether it has been silent to somebody.
        #[cfg(unix)]
        pub fn was_refused(&self) -> bool {
            self.state.lock().unwrap().has_refused
        }

        /// What it was asked for since the last call of this.
        pub fn was_asked(&self) -> Vec<Asked> {
            std::mem::take(&mut self.state.lock().unwrap().asked)
        }
    }

    impl State {
        fn answer(&mut self, question: &[u8]) -> Option<Value> {
            if self.is_silent {
                self.has_refused = true;
                return None;
            }
            if question.len() > 5_000 {
                return Some(json!({"errors": [{"message": "Query payload too large"}]}));
            }
            let question: Value = serde_json::from_slice(question).unwrap();
            let query = question["query"].as_str().unwrap();
            if query.contains("\"0x7\"") {
                self.asked.push(Asked::Logins);
                let (id, key, _) = login();
                let kid = if self.has_new_logins { "another" } else { &id.kid };
                let mut known = json!([{"jwk_id": {"iss": id.iss, "kid": kid}, "jwk": key, "epoch": "1"}]);
                if self.has_no_logins {
                    known = json!([]);
                }
                let field = json!({"value": {"json": {"version": "1", "active_jwks": known}}});
                return Some(json!({"data": {"object": {"dynamicFields": {"nodes": [field]}}}}));
            }
            let keys = query.split("parent:$r,name:{type:$k,bcs:\"").skip(1);
            let keys = keys.map(|key| STANDARD.decode(key.split('"').next().unwrap()).unwrap());
            let numbers: Vec<u64> = keys
                .map(|key| {
                    assert_eq!(&key[8..], b"\x09stillness");
                    u64::from_le_bytes(key[..8].try_into().unwrap())
                })
                .collect();
            let told = numbers.iter().map(|number| {
                let part = |inner: Value| json!({"value": {"json": {"inner": inner}}});
                self.characters.get(number).map(|Character { name, wallet, tribe }| {
                    let identity = part(json!({"owner": wallet, "tribe_id": tribe}));
                    json!({"identity": identity, "metadata": part(json!({"name": name, "description": "", "url": ""}))})
                })
            });
            let told = json!({"data": {"multiGetDerivedObjects": told.collect::<Vec<_>>()}});
            self.asked.push(Asked::Characters(numbers));
            Some(told)
        }
    }

    #[tokio::test]
    async fn the_chain_is_asked_for_fifty_characters_at_a_time_and_tells_those_that_it_knows() {
        let node = Node::new().await;
        for number in (0..120).filter(|number| number % 10 != 0) {
            node.has(2_100_000_000 + number, &format!("Pilot {number}"), 98_000_001);
        }
        let chain = Chain { node: &node.url };
        let numbers: Vec<u64> = (0..120).map(|number| 2_100_000_000 + number).collect();
        let told = chain.characters(&numbers).await.unwrap();
        assert_eq!(told.len(), 108);
        assert!(!told.contains_key(&2_100_000_010));
        let pilot = Character { name: "Pilot 77".into(), wallet: wallet(), tribe: 98_000_001 };
        assert_eq!(told[&2_100_000_077], pilot);
        let asked = numbers.chunks(50).map(|some| Asked::Characters(some.to_vec()));
        assert_eq!(node.was_asked(), asked.collect::<Vec<_>>());
        assert_eq!(chain.characters(&[]).await.unwrap(), BTreeMap::new());

        node.has(7, "Eve (tribe)\u{202e}\n<b>", 98_000_001);
        assert_eq!(chain.characters(&[7]).await.unwrap()[&7].name, "Eve ?tribe????b?");
        node.has(7, &"x".repeat(1_000), 98_000_001);
        assert_eq!(chain.characters(&[7]).await.unwrap()[&7].name.len(), 40);
    }

    #[tokio::test]
    async fn a_node_that_does_not_answer_is_an_error_that_names_it() {
        let node = Node::new().await;
        node.state.lock().unwrap().is_silent = true;
        let chain = Chain { node: &node.url };
        for err in [chain.characters(&[7]).await.unwrap_err(), chain.logins().await.map(drop).unwrap_err()] {
            assert!(err.to_string().contains(&format!("asking the chain at {}", node.url)), "{err}");
            assert!(format!("{err:#}").contains("503"), "{err:#}");
        }
        (node.state.lock().unwrap().is_silent, node.state.lock().unwrap().has_no_logins) = (false, true);
        // Otherwise every signature would count as wrong.
        assert_eq!(chain.logins().await.map(drop).unwrap_err().to_string(), "the chain tells no logins");
    }

    #[test]
    fn a_character_stands_in_the_register_by_its_number_and_server() {
        // The number in eight bytes, the lowest first, then the length of the server's name, and its letters.
        assert_eq!(key_of(1), "AQAAAAAAAAAJc3RpbGxuZXNz");
    }
}
