import { execFile } from "child_process";
import * as vscode from "vscode";
import {
  LanguageClient,
  LanguageClientOptions,
  ServerOptions,
} from "vscode-languageclient/node";

let client: LanguageClient | undefined;

export async function activate(context: vscode.ExtensionContext): Promise<void> {
  const cfg = vscode.workspace.getConfiguration("kolv");
  const kolvBin = cfg.get<string>("lsp.path", "kolv");
  const explainOverlay = cfg.get<boolean>("explain.overlay", true);

  const serverOptions: ServerOptions = {
    command: kolvBin,
    args: ["lsp"],
  };

  const clientOptions: LanguageClientOptions = {
    documentSelector: [{ scheme: "file", language: "kolv" }],
    initializationOptions: { explainOverlay },
  };

  client = new LanguageClient("kolv", "Kolv Language Server", serverOptions, clientOptions);
  await client.start();

  const channel = vscode.window.createOutputChannel("Kolv Explain");
  context.subscriptions.push(
    channel,
    vscode.commands.registerCommand("kolv.explainFunction", () => {
      const editor = vscode.window.activeTextEditor;
      if (!editor || editor.document.languageId !== "kolv") {
        return;
      }
      const filePath = editor.document.uri.fsPath;
      const wordRange = editor.document.getWordRangeAtPosition(editor.selection.active);
      const fnName = wordRange ? editor.document.getText(wordRange) : undefined;
      const args = ["explain", "--json", ...(fnName ? ["--fn", fnName] : []), filePath];
      execFile(kolvBin, args, (err, stdout, stderr) => {
        channel.clear();
        if (err) {
          channel.appendLine(stderr || err.message);
        } else {
          channel.appendLine(stdout);
        }
        channel.show(true);
      });
    }),
  );
}

export async function deactivate(): Promise<void> {
  if (client) {
    await client.stop();
    client = undefined;
  }
}
