"""Publicação opcional dos resultados de cada cenário numa página do Notion.

Desligada por padrão (``notion.ativo: false``). O token nunca fica no código: é lido
da variável de ambiente ``NOTION_TOKEN`` ou, no Colab, dos *Secrets* (``NOTION_TOKEN``).
Requer o pacote opcional ``notion-client`` (``pip install .[notion]``).
"""

from __future__ import annotations

import logging
import os
import re
import time

log = logging.getLogger(__name__)

LIMITE_TEXTO = 2000   # caracteres por bloco de texto
LIMITE_BLOCOS = 100   # blocos por requisição


def obter_token() -> str:
    token = os.environ.get("NOTION_TOKEN")
    if not token:
        try:
            from google.colab import userdata  # type: ignore
            token = userdata.get("NOTION_TOKEN")
        except Exception:
            token = None
    if not token:
        raise RuntimeError("Defina NOTION_TOKEN (variável de ambiente ou Secrets do Colab).")
    return token


def cliente():
    from notion_client import Client
    return Client(auth=obter_token())


def notion_page_id(valor: str) -> str:
    """Aceita o ID puro, o slug ('Titulo-<id>') ou a URL da página."""
    m = re.search(r"[0-9a-fA-F]{32}$", valor.split("?")[0].replace("-", ""))
    return m.group(0) if m else valor


def drive_url(path: str, tentativas: int = 30, espera: float = 2) -> str | None:
    """Link do Google Drive para um caminho do Drive montado no Colab (ou None)."""
    if not str(path).startswith("/content/drive"):
        return None
    for _ in range(tentativas):
        try:
            file_id = os.getxattr(path, "user.drive.id").decode()
            if file_id:
                if os.path.isdir(path):
                    return f"https://drive.google.com/drive/folders/{file_id}"
                return f"https://drive.google.com/file/d/{file_id}/view"
        except OSError:
            pass
        time.sleep(espera)
    return None


def _rt(texto, url=None, bold=False):
    item = {"type": "text", "text": {"content": str(texto)[:LIMITE_TEXTO]}}
    if url:
        item["text"]["link"] = {"url": url}
    if bold:
        item["annotations"] = {"bold": True}
    return item


def _heading(texto):
    return {"object": "block", "type": "heading_2", "heading_2": {"rich_text": [_rt(texto)]}}


def _paragrafo(*rich_text):
    return {"object": "block", "type": "paragraph", "paragraph": {"rich_text": list(rich_text)}}


def _bullet(*rich_text):
    return {"object": "block", "type": "bulleted_list_item",
            "bulleted_list_item": {"rich_text": list(rich_text)}}


def _codigo(texto):
    return {"object": "block", "type": "code",
            "code": {"language": "plain text", "rich_text": [_rt(texto)]}}


def _tabela(df):
    linhas = [list(df.columns)] + df.astype(str).values.tolist()
    return {"object": "block", "type": "table", "table": {
        "table_width": len(df.columns), "has_column_header": True, "has_row_header": False,
        "children": [{"type": "table_row", "table_row": {"cells": [[_rt(v)] for v in linha]}}
                     for linha in linhas]}}


def salvar_cenario(nome_cenario: str, features: list[str], pipelines: dict, tabelas: dict,
                   save_dir, parametros: dict, parent_id: str, client=None) -> dict:
    """Cria uma página com parâmetros, tabelas e classificadores de um cenário."""
    client = client or cliente()
    save_dir = str(save_dir)
    link_pasta = drive_url(save_dir)
    imagens = sorted(f for f in os.listdir(save_dir) if f.endswith(".png"))

    blocos = [_heading("Imagens no Google Drive")]
    blocos.append(_paragrafo(_rt("📁 Abrir pasta com as imagens do cenário", url=link_pasta, bold=True))
                  if link_pasta else _paragrafo(_rt(f"Link do Drive indisponível. Caminho: {save_dir}")))
    blocos.append(_paragrafo(_rt(f"{len(imagens)} imagens: " + ", ".join(imagens))))

    blocos.append(_heading("Parâmetros"))
    for chave, valor in parametros.items():
        blocos.append(_bullet(_rt(f"{chave}: ", bold=True), _rt(valor)))
    blocos.append(_bullet(_rt(f"features ({len(features)}): ", bold=True), _rt(", ".join(features))))

    blocos += [_heading("Resultados Médios (em %)"), _tabela(tabelas["medios"]),
               _heading("Melhor Repetição por Modelo (em %)"), _tabela(tabelas["melhores"]),
               _heading("Classificadores")]
    blocos += [_codigo(f"{nome}: {p.named_steps['classifier']}") for nome, p in pipelines.items()]

    pagina = client.pages.create(
        parent={"page_id": notion_page_id(parent_id)},
        properties={"title": [{"text": {"content":
                                        f"Monte Carlo - {nome_cenario} - {parametros['execução']}"}}]},
        children=blocos[:LIMITE_BLOCOS],
    )
    log.info("%s salvo no Notion: %s", nome_cenario, pagina["url"])
    return pagina
