"""Ingest: comments.json → self-contained WorkItems.

comments.json is a JSON ARRAY of posts, each NESTING its own comments — not a
flat list. Posts have post_id/platform/post_text/comments[] and NO author;
comments have comment_id/author/text and NO post_id/platform of their own.

The loader:
  1. Validates the whole file against the wire models with a single
     TypeAdapter(list[RawPost]).validate_json(...) so a malformed shape fails
     loudly at the boundary — the first line of untrusted-input defense.
  2. Flattens posts→comments and DENORMALIZES the parent's post_id + platform
     onto each Comment, and the parent's post_text onto the WorkItem, so every
     work item is self-contained downstream.

INVARIANT: the comment text captured here is DATA. It lands in Comment.text and
is never interpolated into an instruction channel anywhere in the pipeline.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import TypeAdapter

from .models import Comment, RawPost, WorkItem

_RAW_POSTS = TypeAdapter(list[RawPost])


def load_work_items(path: Path) -> list[WorkItem]:
    """Read + validate comments.json and return one WorkItem per comment.

    Raises pydantic.ValidationError (loudly) if the file shape is wrong.
    """
    raw_bytes = path.read_bytes()
    posts = _RAW_POSTS.validate_json(raw_bytes)  # fails loudly on bad shape

    items: list[WorkItem] = []
    for post in posts:
        for raw_comment in post.comments:
            comment = Comment(
                id=raw_comment.comment_id,
                post_id=post.post_id,        # denormalized from parent post
                platform=post.platform,      # denormalized from parent post
                author=raw_comment.author,
                text=raw_comment.text,
            )
            items.append(WorkItem(comment=comment, post_text=post.post_text))
    return items
