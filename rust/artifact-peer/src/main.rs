use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use prost::Message;
use sha2::{Digest, Sha256};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, Mutex};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tonic::{Request, Response, Status, Streaming};

mod wire {
    tonic::include_proto!("orchestrator.artifact.v1");
}

use wire::artifact_peer_server::{ArtifactPeer, ArtifactPeerServer};
use wire::{reply, request, Field, Limits, Projection, Reference, Released, Reply};

const MAX_BYTES: usize = 1024 * 1024;
const MAX_ARTIFACTS: usize = 64;
const LEASE: Duration = Duration::from_secs(60);

struct Artifact {
    revision: String,
    fields: Vec<Field>,
    expires: Instant,
}

#[derive(Default)]
struct Peer {
    artifacts: std::sync::Arc<Mutex<HashMap<String, Artifact>>>,
}

impl Peer {
    async fn operation(&self, operation: request::Operation) -> Result<reply::Result, Status> {
        let mut artifacts = self.artifacts.lock().await;
        let now = Instant::now();
        artifacts.retain(|_, artifact| artifact.expires > now);
        match operation {
            request::Operation::Put(put) => {
                if put.encoded_len() > MAX_BYTES {
                    return Err(Status::resource_exhausted("artifact exceeds byte limit"));
                }
                let mut names = HashSet::new();
                if put.artifact_id.is_empty()
                    || put.run_id.is_empty()
                    || put.node_id.is_empty()
                    || put.fields.is_empty()
                    || put
                        .fields
                        .iter()
                        .any(|field| field.name.is_empty() || !names.insert(&field.name))
                {
                    return Err(Status::invalid_argument(
                        "invalid artifact identity or fields",
                    ));
                }
                let revision = format!("{:x}", Sha256::digest(put.encode_to_vec()));
                if let Some(record) = artifacts.get(&put.artifact_id) {
                    if record.revision != revision {
                        return Err(Status::already_exists(
                            "artifact ID belongs to another revision",
                        ));
                    }
                } else {
                    if artifacts.len() >= MAX_ARTIFACTS {
                        return Err(Status::resource_exhausted("artifact store is full"));
                    }
                    artifacts.insert(
                        put.artifact_id.clone(),
                        Artifact {
                            revision: revision.clone(),
                            fields: put.fields,
                            expires: now + LEASE,
                        },
                    );
                }
                Ok(reply::Result::Reference(Reference {
                    artifact_id: put.artifact_id,
                    revision,
                }))
            }
            request::Operation::Read(read) => {
                let reference = read
                    .reference
                    .ok_or_else(|| Status::invalid_argument("reference required"))?;
                let artifact = find(&artifacts, &reference)?;
                let fields = if read.fields.is_empty() {
                    artifact.fields.clone()
                } else {
                    let mut names = HashSet::new();
                    let mut fields = Vec::new();
                    for name in &read.fields {
                        if !names.insert(name) {
                            return Err(Status::invalid_argument("duplicate requested field"));
                        }
                        let field = artifact
                            .fields
                            .iter()
                            .find(|field| &field.name == name)
                            .ok_or_else(|| Status::not_found("field not found"))?;
                        fields.push(field.clone());
                    }
                    fields
                };
                Ok(reply::Result::Projection(Projection { fields }))
            }
            request::Operation::Release(release) => {
                let reference = release
                    .reference
                    .ok_or_else(|| Status::invalid_argument("reference required"))?;
                if artifacts.contains_key(&reference.artifact_id) {
                    find(&artifacts, &reference)?;
                    artifacts.remove(&reference.artifact_id);
                }
                Ok(reply::Result::Released(Released {}))
            }
            request::Operation::Hello(_) => {
                Err(Status::failed_precondition("handshake already completed"))
            }
        }
    }
}

fn find<'a>(
    artifacts: &'a HashMap<String, Artifact>,
    reference: &Reference,
) -> Result<&'a Artifact, Status> {
    artifacts
        .get(&reference.artifact_id)
        .filter(|artifact| artifact.revision == reference.revision)
        .ok_or_else(|| Status::not_found("artifact revision unavailable"))
}

#[tonic::async_trait]
impl ArtifactPeer for Peer {
    type ExchangeStream = ReceiverStream<Result<Reply, Status>>;

    async fn exchange(
        &self,
        inbound: Request<Streaming<wire::Request>>,
    ) -> Result<Response<Self::ExchangeStream>, Status> {
        let mut stream = inbound.into_inner();
        let peer = Peer {
            artifacts: self.artifacts.clone(),
        };
        let (sender, receiver) = mpsc::channel(1);
        tokio::spawn(async move {
            let first = stream.message().await;
            if !matches!(
                first,
                Ok(Some(wire::Request {
                    operation: Some(request::Operation::Hello(wire::Hello { version: 1 }))
                }))
            ) {
                let _ = sender
                    .send(Err(Status::failed_precondition(
                        "protocol v1 handshake required",
                    )))
                    .await;
                return;
            }
            let limits = reply::Result::Limits(Limits {
                version: 1,
                max_artifact_bytes: MAX_BYTES as u32,
                lease_seconds: LEASE.as_secs() as u32,
            });
            if sender
                .send(Ok(Reply {
                    result: Some(limits),
                }))
                .await
                .is_err()
            {
                return;
            }
            loop {
                let result = match stream.message().await {
                    Ok(Some(message)) => match message.operation {
                        Some(operation) => peer.operation(operation).await,
                        None => Err(Status::invalid_argument("operation required")),
                    },
                    Ok(None) => break,
                    Err(error) => Err(error),
                };
                let failed = result.is_err();
                if sender
                    .send(result.map(|value| Reply {
                        result: Some(value),
                    }))
                    .await
                    .is_err()
                    || failed
                {
                    break;
                }
            }
        });
        Ok(Response::new(ReceiverStream::new(receiver)))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let port = std::env::args()
        .nth(1)
        .map(|arg| arg.parse())
        .transpose()?
        .unwrap_or(50061);
    let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port)).await?;
    println!("{}", listener.local_addr()?);
    tonic::transport::Server::builder()
        .add_service(ArtifactPeerServer::new(Peer::default()))
        .serve_with_incoming(TcpListenerStream::new(listener))
        .await?;
    Ok(())
}
