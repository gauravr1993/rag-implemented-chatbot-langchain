import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# 1. LOAD DOCUMENTS
# ============================================================

def load_documents(data_dir: str) -> list[Document]:
    """
    Load all .txt files from the data directory.
    """

    loader = DirectoryLoader(
        data_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )

    documents = loader.load()

    print(f"Loaded documents: {len(documents)}")

    return documents


# ============================================================
# 2. PREPROCESS DOCUMENTS
# ============================================================

def preprocess_documents(documents: list[Document]) -> list[Document]:
    """
    Clean text and add useful metadata.

    - Extract district from filename
    - Replace {district} placeholders
    - Normalize line endings
    - Remove unnecessary blank lines
    """

    processed_docs = []

    for doc in documents:

        source = doc.metadata.get("source", "")
        district = Path(source).stem

        text = doc.page_content

        # Normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Replace placeholder
        text = text.replace("{district}", district)

        # Remove trailing whitespace
        lines = [line.strip() for line in text.split("\n")]

        # Remove empty lines
        lines = [line for line in lines if line]

        # Reconstruct document
        text = "\n".join(lines)

        metadata = {
            **doc.metadata,
            "district": district,
            "file_type": "txt",
        }

        processed_docs.append(
            Document(
                page_content=text,
                metadata=metadata,
            )
        )

    print(f"Preprocessed documents: {len(processed_docs)}")

    return processed_docs


# ============================================================
# SECTION HEADING PATTERNS
# ============================================================

# Matches:
# **Temperature and Plant Growth:**
# **Insights for Farmers:**
BOLD_HEADING_PATTERN = re.compile(
    r"^\*\*(.+?)\*\*\s*$",
    re.MULTILINE
)

# Matches:
# ### Summary
# ### Insights
# #### Insights for Farmers
# ## Summary
MARKDOWN_HEADING_PATTERN = re.compile(
    r"^#{2,4}\s+(.+?)\s*$",
    re.MULTILINE
)

def split_into_sections(documents: list[Document]) -> list[Document]:
    """
    Split documents using both heading styles found in the dataset.

    Supported:

        **Temperature and Plant Growth:**

        ### Summary

        #### Insights for Farmers

    The heading itself is NOT stored as a separate Document.
    """

    sections = []

    for doc in documents:

        text = doc.page_content

        # ----------------------------------------------------
        # Find ALL headings
        # ----------------------------------------------------

        matches = []

        for match in BOLD_HEADING_PATTERN.finditer(text):
            matches.append({
                "start": match.start(),
                "end": match.end(),
                "title": match.group(1).strip(),
            })

        for match in MARKDOWN_HEADING_PATTERN.finditer(text):
            matches.append({
                "start": match.start(),
                "end": match.end(),
                "title": match.group(1).strip(),
            })

        # Sort headings by their position in the document
        matches.sort(key=lambda x: x["start"])

        # Remove duplicate matches if necessary
        unique_matches = []

        for match in matches:

            if not unique_matches:
                unique_matches.append(match)
                continue

            previous = unique_matches[-1]

            if match["start"] != previous["start"]:
                unique_matches.append(match)

        matches = unique_matches

        # ----------------------------------------------------
        # No headings found
        # ----------------------------------------------------

        if not matches:

            sections.append(
                Document(
                    page_content=text.strip(),
                    metadata={
                        **doc.metadata,
                        "section": None,
                    },
                )
            )

            continue

        # ----------------------------------------------------
        # Process each section
        # ----------------------------------------------------

        for i, match in enumerate(matches):

            section_title = match["title"].strip().rstrip(":").strip()

            content_start = match["end"]

            if i + 1 < len(matches):
                content_end = matches[i + 1]["start"]
            else:
                content_end = len(text)

            content = text[content_start:content_end].strip()

            # Ignore empty sections
            if not content:
                continue

            sections.append(
                Document(
                    page_content=content,
                    metadata={
                        **doc.metadata,
                        "section": section_title,
                    },
                )
            )

    print(f"Semantic sections: {len(sections)}")

    return sections

# ============================================================
# 4. CHUNK SEMANTIC SECTIONS
# ============================================================

def create_chunks(
    sections: list[Document],
    max_chunk_size: int = 600,
    chunk_overlap: int = 50,
) -> list[Document]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
    )

    chunks = []

    for section_doc in sections:

        content = section_doc.page_content.strip()

        district = section_doc.metadata.get("district")
        section_title = section_doc.metadata.get("section")

        # -----------------------------------------------
        # Build retrieval context
        # -----------------------------------------------

        context_parts = []

        if district:
            context_parts.append(f"District: {district}")

        if section_title:
            context_parts.append(f"Section: {section_title}")

        context = "\n".join(context_parts)

        # -----------------------------------------------
        # Small section
        # -----------------------------------------------

        if len(content) <= max_chunk_size:

            final_content = f"{context}\n\n{content}"

            chunks.append(
                Document(
                    page_content=final_content,
                    metadata={
                        **section_doc.metadata,
                        "chunk_type": "section",
                    },
                )
            )

            continue

        # -----------------------------------------------
        # Large section
        # -----------------------------------------------

        content_chunks = splitter.split_text(content)

        for chunk in content_chunks:

            final_content = f"{context}\n\n{chunk}"

            chunks.append(
                Document(
                    page_content=final_content,
                    metadata={
                        **section_doc.metadata,
                        "chunk_type": "section_chunk",
                    },
                )
            )

    print(f"Final chunks: {len(chunks)}")

    return chunks


# ============================================================
# 5. COMPLETE PIPELINE
# ============================================================

def build_documents(
    data_dir: str,
    max_chunk_size: int = 600,
    chunk_overlap: int = 50,
) -> list[Document]:

    # Step 1
    documents = load_documents(data_dir)

    # Step 2
    documents = preprocess_documents(documents)

    # Step 3
    sections = split_into_sections(documents)

    # Step 4
    chunks = create_chunks(
        sections,
        max_chunk_size=max_chunk_size,
        chunk_overlap=chunk_overlap,
    )

    return chunks