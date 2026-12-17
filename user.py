import streamlit as st
import networkx as nx
import pandas as pd
import requests

from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse, urldefrag
from collections import deque
from streamlit_agraph import agraph, Node, Edge, Config
import time


# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Web Crawler & PageRank",
    page_icon="🌐",
    layout="wide"
)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; WebCrawler/1.0)"
}


# ==========================================
# URL NORMALIZATION
# ==========================================

def normalize_url(url):

    url = urldefrag(url)[0]
    parsed = urlparse(url)

    if parsed.scheme not in ["http", "https"]:
        return None

    if not parsed.netloc:
        return None

    return url.rstrip("/")


# ==========================================
# WEB CRAWLER
# ==========================================

def crawl_website(start_url, max_pages, max_depth, delay):

    graph = nx.DiGraph()

    visited = set()
    queued = set()

    queue = deque()
    results = []

    start_url = normalize_url(start_url)

    if not start_url:
        return graph, results

    queue.append((start_url, 0))
    queued.add(start_url)

    session = requests.Session()
    session.headers.update(HEADERS)

    while queue and len(visited) < max_pages:

        current_url, depth = queue.popleft()

        if current_url in visited:
            continue

        visited.add(current_url)

        try:

            response = session.get(
                current_url,
                timeout=10
            )

            status = response.status_code

            content_type = response.headers.get(
                "Content-Type", ""
            )

            if "text/html" not in content_type:

                graph.add_node(current_url)

                results.append({
                    "URL": current_url,
                    "Title": "-",
                    "Depth": depth,
                    "Total Links": 0,
                    "Status": str(status)
                })

                continue

            soup = BeautifulSoup(
                response.text,
                "html.parser"
            )

            title = (
                soup.title.get_text(strip=True)
                if soup.title
                else current_url
            )

            graph.add_node(
                current_url,
                title=title,
                depth=depth
            )

            links = set()

            # Ekstraksi URL
            for a in soup.find_all("a", href=True):

                link = urljoin(
                    current_url,
                    a["href"]
                )

                link = normalize_url(link)

                if not link:
                    continue

                links.add(link)

            # Pembentukan Edge dan Node
            for link in links:

                graph.add_node(link)

                graph.add_edge(
                    current_url,
                    link
                )

                # Batasi kedalaman crawling
                if depth >= max_depth:
                    continue

                if link in visited or link in queued:
                    continue

                queue.append((link, depth + 1))
                queued.add(link)

            results.append({
                "URL": current_url,
                "Title": title,
                "Depth": depth,
                "Total Links": len(links),
                "Status": str(status)
            })

            time.sleep(delay)

        except requests.RequestException as e:

            graph.add_node(current_url)

            results.append({
                "URL": current_url,
                "Title": "-",
                "Depth": depth,
                "Total Links": 0,
                "Status": f"Error: {str(e)[:50]}"
            })

    session.close()

    return graph, results


# ==========================================
# PAGERANK
# ==========================================

def calculate_pagerank(graph, damping):

    if len(graph.nodes) == 0:
        return {}

    return nx.pagerank(
        graph,
        alpha=damping,
        max_iter=100,
        tol=1e-6
    )


# ==========================================
# GRAPH VISUALIZATION
# ==========================================

def visualize_graph(graph, pagerank):

    nodes = []
    edges = []

    for node in graph.nodes:

        score = pagerank.get(node, 0)

        parsed = urlparse(node)

        label = parsed.netloc + parsed.path

        if len(label) > 25:
            label = label[:22] + "..."

        # Warna berdasarkan PageRank
        if score >= 0.1:
            color = "#EF4444"

        elif score >= 0.05:
            color = "#F59E0B"

        else:
            color = "#3B82F6"

        nodes.append(
            Node(
                id=node,
                label=label,
                title=node,
                size=15 + score * 1500,
                color=color,
                shape="dot"
            )
        )

    for source, target in graph.edges:

        edges.append(
            Edge(
                source=source,
                target=target,
                color="#94A3B8"
            )
        )

    config = Config(
        width="100%",
        height=700,
        directed=True,
        physics=False,
        hierarchical=False,
        nodeHighlightBehavior=True,
        highlightColor="#10B981",
        collapsible=False
    )

    selected_node = agraph(
        nodes=nodes,
        edges=edges,
        config=config
    )

    return selected_node


# ==========================================
# NODE DETAILS
# ==========================================

def show_node_details(graph, pagerank, selected_node):

    if selected_node not in graph.nodes:
        return

    st.divider()
    st.subheader("Detail Node")

    node = selected_node

    title = graph.nodes[node].get(
        "title", "-"
    )

    incoming = list(graph.predecessors(node))
    outgoing = list(graph.successors(node))

    score = pagerank.get(node, 0)

    st.write("**URL:**")
    st.code(node, language=None)

    st.write("**Judul Halaman:**")
    st.write(title)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Link Masuk",
        len(incoming)
    )

    c2.metric(
        "Link Keluar",
        len(outgoing)
    )

    c3.metric(
        "PageRank",
        f"{score:.6f}"
    )

    # Link masuk
    with st.expander(
        f"Link yang Masuk ({len(incoming)})",
        expanded=True
    ):

        if incoming:

            df_incoming = pd.DataFrame({
                "Source URL": incoming
            })

            st.dataframe(
                df_incoming,
                width="stretch",
                hide_index=True
            )

        else:

            st.info("Tidak ada link yang masuk.")

    # Link keluar
    with st.expander(
        f"Link yang Keluar ({len(outgoing)})",
        expanded=True
    ):

        if outgoing:

            df_outgoing = pd.DataFrame({
                "Target URL": outgoing
            })

            st.dataframe(
                df_outgoing,
                width="stretch",
                hide_index=True
            )

        else:

            st.info("Tidak ada link yang keluar.")


# ==========================================
# STREAMLIT INTERFACE
# ==========================================

st.title("🌐 Web Crawler & PageRank Analyzer")

st.write(
    "Sistem crawling website untuk mengekstraksi URL, "
    "membentuk graph, dan menghitung PageRank."
)

st.divider()

st.subheader("Konfigurasi Crawling")

col1, col2 = st.columns(2)

with col1:

    start_url = st.text_input(
        "URL Website",
        placeholder="https://example.com"
    )

    max_pages = st.number_input(
        "Max Pages",
        min_value=1,
        max_value=500,
        value=50
    )

with col2:

    max_depth = st.number_input(
        "Max Depth",
        min_value=0,
        max_value=10,
        value=2
    )

    delay = st.number_input(
        "Delay (detik)",
        min_value=0.0,
        max_value=10.0,
        value=0.5,
        step=0.5
    )

damping = st.slider(
    "Damping Factor",
    min_value=0.0,
    max_value=0.99,
    value=0.85,
    step=0.01
)

st.caption(
    "Damping Factor digunakan dalam perhitungan PageRank."
)


# ==========================================
# RUN CRAWLING
# ==========================================

if st.button("🚀 Mulai Crawling", type="primary"):

    if not start_url.strip():

        st.error("Masukkan URL website terlebih dahulu.")

    else:

        if not start_url.startswith(("http://", "https://")):
            start_url = "https://" + start_url

        with st.spinner("Sedang melakukan crawling..."):

            graph, results = crawl_website(
                start_url,
                int(max_pages),
                int(max_depth),
                float(delay)
            )

            pagerank = calculate_pagerank(
                graph,
                damping
            )

        st.session_state["graph"] = graph
        st.session_state["results"] = results
        st.session_state["pagerank"] = pagerank
        st.session_state["selected_node"] = None

        st.success("Crawling berhasil diselesaikan!")


# ==========================================
# DISPLAY RESULTS
# ==========================================

if "graph" in st.session_state:

    graph = st.session_state["graph"]
    results = st.session_state["results"]
    pagerank = st.session_state["pagerank"]

    st.divider()

    # ======================================
    # SUMMARY
    # ======================================

    st.subheader("Ringkasan Crawling")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Halaman Dikunjungi",
        len(results)
    )

    c2.metric(
        "Total Node",
        graph.number_of_nodes()
    )

    c3.metric(
        "Total Edge",
        graph.number_of_edges()
    )

    # ======================================
    # GRAPH
    # ======================================

    st.divider()

    st.subheader("Visualisasi Graph")

    st.caption(
        "Klik salah satu node untuk melihat informasi halaman "
        "dan hubungan tautannya."
    )

    selected_node = visualize_graph(
        graph,
        pagerank
    )

    if selected_node:

        st.session_state["selected_node"] = selected_node

    current_selection = st.session_state.get(
        "selected_node"
    )

    if current_selection:

        show_node_details(
            graph,
            pagerank,
            current_selection
        )

    else:

        st.info(
            "Pilih salah satu node pada graph untuk melihat detailnya."
        )

    # ======================================
    # PAGERANK RANKING
    # ======================================

    st.divider()

    st.subheader("Top 10 PageRank")

    ranking = sorted(
        pagerank.items(),
        key=lambda x: x[1],
        reverse=True
    )

    ranking_data = []

    for rank, (url, score) in enumerate(
        ranking,
        start=1
    ):
        page_title = graph.nodes.get(url, {}).get("title") if hasattr(graph, "nodes") else None
        if not page_title:
            page_title = "-"

        ranking_data.append({
            "Rank": rank,
            "Nama Halaman": page_title,
            "URL": url,
            "PageRank": score,
            "In-Degree": graph.in_degree(url),
            "Out-Degree": graph.out_degree(url)
        })

    df_ranking = pd.DataFrame(ranking_data)

    st.dataframe(
        df_ranking.head(10),
        width="stretch",
        hide_index=True
    )

    # ======================================
    # CRAWLING DATA
    # ======================================

    st.divider()

    st.subheader("Data Hasil Crawling")

    df_results = pd.DataFrame(results)

    st.dataframe(
        df_results,
        width="stretch",
        hide_index=True
    )

    # ======================================
    # EDGE DATA
    # ======================================

    st.divider()

    st.subheader("Hubungan Antar Halaman (Edges)")

    edge_data = []

    for source, target in graph.edges:

        edge_data.append({
            "Source": source,
            "Target": target
        })

    df_edges = pd.DataFrame(edge_data)

    st.dataframe(
        df_edges,
        width="stretch",
        hide_index=True
    )

    # ======================================
    # DOWNLOAD
    # ======================================

    st.divider()

    st.subheader("Download Hasil")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.download_button(
            "Download Ranking CSV",
            df_ranking.to_csv(index=False),
            "pagerank.csv",
            "text/csv"
        )

    with c2:

        st.download_button(
            "Download Crawling CSV",
            df_results.to_csv(index=False),
            "crawling_results.csv",
            "text/csv"
        )

    with c3:

        st.download_button(
            "Download Edge CSV",
            df_edges.to_csv(index=False),
            "graph_edges.csv",
            "text/csv"
        )
