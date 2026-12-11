package snapshot

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"
)

const walFileName = "events.wal"

type walRecord struct {
	Type     string        `json:"type"`
	At       time.Time     `json:"at"`
	Kind     string        `json:"kind,omitempty"`
	ID       string        `json:"id,omitempty"`
	Model    *ModelVersion `json:"model,omitempty"`
	Label    *LabelVersion `json:"label,omitempty"`
	Batch    *BatchSpec    `json:"batch,omitempty"`
	Event    *Event        `json:"event,omitempty"`
	Snapshot *Snapshot     `json:"snapshot,omitempty"`
}

// WAL is an append-only JSONL log. The hot in-memory path does not require a
// data directory; durability is enabled only when Store is opened with one.
type WAL struct {
	mu     sync.Mutex
	file   *os.File
	writer *bufio.Writer
}

func openWAL(path string) (*WAL, error) {
	file, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR|os.O_APPEND, 0o644)
	if err != nil {
		return nil, err
	}
	return &WAL{file: file, writer: bufio.NewWriterSize(file, 1<<20)}, nil
}

func readWALRecords(path string) ([]walRecord, error) {
	file, err := os.Open(path)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer file.Close()

	scanner := bufio.NewScanner(file)
	scanner.Buffer(make([]byte, 0, 64*1024), 64*1024*1024)
	var records []walRecord
	for scanner.Scan() {
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 {
			continue
		}
		var record walRecord
		if err := json.Unmarshal(line, &record); err != nil {
			// A torn tail record is not a committed record. Complete records
			// before it are still replayed.
			continue
		}
		records = append(records, record)
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	return records, nil
}

func (w *WAL) Append(record walRecord) error {
	if w == nil {
		return nil
	}
	w.mu.Lock()
	defer w.mu.Unlock()

	data, err := json.Marshal(record)
	if err != nil {
		return err
	}
	if _, err := w.writer.Write(data); err != nil {
		return err
	}
	if err := w.writer.WriteByte('\n'); err != nil {
		return err
	}
	return w.writer.Flush()
}

func (w *WAL) Sync() error {
	if w == nil {
		return nil
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.writer.Flush(); err != nil {
		return err
	}
	return w.file.Sync()
}

func (w *WAL) Close() error {
	if w == nil {
		return nil
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.writer.Flush(); err != nil {
		_ = w.file.Close()
		return err
	}
	if err := w.file.Sync(); err != nil {
		_ = w.file.Close()
		return err
	}
	return w.file.Close()
}

func snapshotPath(dataDir string, version uint64) string {
	return filepath.Join(dataDir, "snapshots", formatVersion(version)+".json")
}

func formatVersion(version uint64) string {
	return fmt.Sprintf("%08d", version)
}
