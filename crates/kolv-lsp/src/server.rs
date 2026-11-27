//! `tower-lsp` JSON-RPC Language Server implementation backed by `kolv-db`.

use std::fmt;

use parking_lot::RwLock;
use tokio::io::{AsyncRead, AsyncWrite};
use tower_lsp::jsonrpc::{Error as JsonRpcError, ErrorCode, Result as LspResult};
use tower_lsp::lsp_types::{
    CodeActionOptions, CodeActionParams, CodeActionProviderCapability, CodeActionResponse,
    CompletionOptions, CompletionParams, CompletionResponse, Diagnostic as LspDiagnostic,
    DidChangeTextDocumentParams, DidCloseTextDocumentParams, DidOpenTextDocumentParams,
    DidSaveTextDocumentParams, DocumentFormattingParams, GotoDefinitionParams,
    GotoDefinitionResponse, Hover, HoverParams, HoverProviderCapability, InitializeParams,
    InitializeResult, InitializedParams, InlayHint, InlayHintParams, Location, MessageType, OneOf,
    ReferenceParams, RenameParams, ServerCapabilities, TextDocumentSyncCapability,
    TextDocumentSyncKind, TextEdit, Url, WorkspaceEdit,
};
use tower_lsp::{Client, LanguageServer, LspService, Server};

use crate::convert::to_lsp_diagnostic;
use crate::handlers;
use crate::inlay;
use crate::state::WorkspaceState;

/// Kolv Language Server actor owning the client notification handle and incremental DB.
pub struct KolvLanguageServer {
    client: Client,
    state: RwLock<WorkspaceState>,
}

impl fmt::Debug for KolvLanguageServer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KolvLanguageServer")
            .field("state", &self.state)
            .finish_non_exhaustive()
    }
}

impl KolvLanguageServer {
    pub fn new(client: Client) -> Self {
        Self {
            client,
            state: RwLock::new(WorkspaceState::new()),
        }
    }

    async fn publish_diagnostics_for(&self, uri: Url) {
        let diags: Vec<LspDiagnostic> = {
            let guard = self.state.read();
            let Some(fid) = guard.file_id(&uri) else {
                return;
            };
            match guard.analyze_diagnostics(fid) {
                Ok(items) => items
                    .iter()
                    .map(|d| to_lsp_diagnostic(d, fid, &|id| guard.lookup_file(id)))
                    .collect(),
                Err(_) => return,
            }
        };
        self.client.publish_diagnostics(uri, diags, None).await;
    }
}

#[tower_lsp::async_trait]
impl LanguageServer for KolvLanguageServer {
    async fn initialize(&self, params: InitializeParams) -> LspResult<InitializeResult> {
        {
            let mut guard = self.state.write();
            if let Some(opts) = &params.initialization_options
                && let Some(explain) = opts
                    .get("explainOverlay")
                    .and_then(serde_json::Value::as_bool)
            {
                guard.set_explain_overlay(explain);
            }
            if let Some(folders) = &params.workspace_folders {
                for folder in folders {
                    if let Ok(path) = folder.uri.to_file_path() {
                        guard.load_workspace_dir(&path);
                    }
                }
            }
            if let Some(root_uri) = &params.root_uri
                && let Ok(path) = root_uri.to_file_path()
            {
                guard.load_workspace_dir(&path);
            }
        }

        Ok(InitializeResult {
            capabilities: ServerCapabilities {
                text_document_sync: Some(TextDocumentSyncCapability::Kind(
                    TextDocumentSyncKind::INCREMENTAL,
                )),
                hover_provider: Some(HoverProviderCapability::Simple(true)),
                code_action_provider: Some(CodeActionProviderCapability::Options(
                    CodeActionOptions {
                        code_action_kinds: Some(vec![
                            tower_lsp::lsp_types::CodeActionKind::QUICKFIX,
                        ]),
                        ..CodeActionOptions::default()
                    },
                )),
                inlay_hint_provider: Some(OneOf::Left(true)),
                definition_provider: Some(OneOf::Left(true)),
                references_provider: Some(OneOf::Left(true)),
                rename_provider: Some(OneOf::Left(true)),
                completion_provider: Some(CompletionOptions {
                    trigger_characters: Some(vec![".".to_owned()]),
                    ..CompletionOptions::default()
                }),
                document_formatting_provider: Some(OneOf::Left(true)),
                ..ServerCapabilities::default()
            },
            server_info: Some(tower_lsp::lsp_types::ServerInfo {
                name: "kolv-lsp".to_owned(),
                version: Some(env!("CARGO_PKG_VERSION").to_owned()),
            }),
        })
    }

    async fn initialized(&self, _: InitializedParams) {
        self.client
            .log_message(MessageType::INFO, "kolv-lsp initialized")
            .await;
    }

    async fn shutdown(&self) -> LspResult<()> {
        Ok(())
    }

    async fn did_open(&self, params: DidOpenTextDocumentParams) {
        let uri = params.text_document.uri;
        self.state.write().open_doc(&uri, params.text_document.text);
        self.publish_diagnostics_for(uri).await;
    }

    async fn did_change(&self, params: DidChangeTextDocumentParams) {
        let uri = params.text_document.uri;
        self.state.write().change_doc(&uri, &params.content_changes);
        self.publish_diagnostics_for(uri).await;
    }

    async fn did_save(&self, params: DidSaveTextDocumentParams) {
        if let Some(text) = params.text {
            self.state.write().open_doc(&params.text_document.uri, text);
        }
        self.publish_diagnostics_for(params.text_document.uri).await;
    }

    async fn did_close(&self, params: DidCloseTextDocumentParams) {
        self.state.write().close_doc(&params.text_document.uri);
        self.client
            .publish_diagnostics(params.text_document.uri, Vec::new(), None)
            .await;
    }

    async fn hover(&self, params: HoverParams) -> LspResult<Option<Hover>> {
        let uri = &params.text_document_position_params.text_document.uri;
        let pos = params.text_document_position_params.position;
        let guard = self.state.read();
        Ok(handlers::hover(&guard, uri, pos).ok().flatten())
    }

    async fn code_action(&self, params: CodeActionParams) -> LspResult<Option<CodeActionResponse>> {
        let guard = self.state.read();
        let actions = handlers::code_actions(&guard, &params.text_document.uri, params.range)
            .unwrap_or_default();
        Ok(Some(actions))
    }

    async fn inlay_hint(&self, params: InlayHintParams) -> LspResult<Option<Vec<InlayHint>>> {
        let guard = self.state.read();
        let hints =
            inlay::inlay_hints(&guard, &params.text_document.uri, params.range).unwrap_or_default();
        Ok(Some(hints))
    }

    async fn goto_definition(
        &self,
        params: GotoDefinitionParams,
    ) -> LspResult<Option<GotoDefinitionResponse>> {
        let uri = &params.text_document_position_params.text_document.uri;
        let pos = params.text_document_position_params.position;
        let guard = self.state.read();
        Ok(handlers::goto_definition(&guard, uri, pos).ok().flatten())
    }

    async fn references(&self, params: ReferenceParams) -> LspResult<Option<Vec<Location>>> {
        let uri = &params.text_document_position.text_document.uri;
        let pos = params.text_document_position.position;
        let guard = self.state.read();
        Ok(
            handlers::references(&guard, uri, pos, params.context.include_declaration)
                .ok()
                .flatten(),
        )
    }

    async fn rename(&self, params: RenameParams) -> LspResult<Option<WorkspaceEdit>> {
        let uri = &params.text_document_position.text_document.uri;
        let pos = params.text_document_position.position;
        let guard = self.state.read();
        match handlers::rename(&guard, uri, pos, &params.new_name) {
            Ok(Ok(edit)) => Ok(edit),
            Ok(Err(msg)) => Err(JsonRpcError {
                code: ErrorCode::InvalidParams,
                message: msg.into(),
                data: None,
            }),
            Err(_) => Ok(None),
        }
    }

    async fn completion(&self, params: CompletionParams) -> LspResult<Option<CompletionResponse>> {
        let uri = &params.text_document_position.text_document.uri;
        let pos = params.text_document_position.position;
        let guard = self.state.read();
        Ok(handlers::completion(&guard, uri, pos).ok().flatten())
    }

    async fn formatting(
        &self,
        params: DocumentFormattingParams,
    ) -> LspResult<Option<Vec<TextEdit>>> {
        let guard = self.state.read();
        Ok(handlers::formatting(&guard, &params.text_document.uri))
    }
}

/// Runs the Kolv LSP server over arbitrary async streams (stdin/stdout or in-process pipes).
pub async fn run_server<I, O>(input: I, output: O)
where
    I: AsyncRead + Unpin,
    O: AsyncWrite,
{
    let (service, socket) = LspService::new(KolvLanguageServer::new);
    Server::new(input, output, socket).serve(service).await;
}

/// Runs the Kolv LSP server on standard input/output streams.
pub async fn run_stdio_server() {
    run_server(tokio::io::stdin(), tokio::io::stdout()).await;
}
