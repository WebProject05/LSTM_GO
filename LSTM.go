package main

import (
	"fmt"
	"strings"
)

// Implements a Byte Pair Encoding (BPE) tokenizer used for preparing text data for the LSTM.
// During training it learns frequent byte-pair merges to create a subword vocabulary.
// Provides Encode() to convert text → token IDs and Decode() to convert token IDs → text.

type Pair struct{ A, B int }

type Tokenizer struct {
	Vocab     map[int]string
	Merges    map[Pair]int // The new pair which has max Frequency.
	VocabSize int          // Total Number of tokens learned.
}

// This function is the brain of the BPE. It trains the model from the raw text on the corpus

/*
targetVocabSize - number of tokens the tokenizer is allowed to learn. Informs when to stop the merging
*/
func NewBPETokenizer(text string, targetVocabSize int) (*Tokenizer, []int) {
	fmt.Println("Training BPE Tokenizer...")
	tokens := make([]int, len(text))

	// Storing the asic values in the tokens as vectors.
	for i, b := range []byte(text) {
		tokens[i] = int(b)
	}

	// Initiation of all the bytes
	vocab := make(map[int]string)
	for i := 0; i < 256; i++ {
		vocab[i] = string([]byte{byte(i)})
	}

	merges := make(map[Pair]int)
	nextID := 256

	for nextID < targetVocabSize {
		counts := make(map[Pair]int)
		for i := 0; i < len(tokens)-1; i++ {
			counts[Pair{tokens[i], tokens[i+1]}]++
		}

		if len(counts) == 0 {
			break
		}

		bestPair := Pair{-1, -1}
		maxCount := -1

		for pair, count := range counts {
			if count > maxCount {
				maxCount = count
				bestPair = pair
			}
		}

		if maxCount < 2 {
			break
		}

		// Merging all the best pairs
		newTokens := make([]int, 0, len(tokens))
		for i := 0; i < len(tokens); i++ {
			if i < len(tokens)-1 && tokens[i] == bestPair.A && tokens[i+1] == bestPair.B {
				newTokens = append(newTokens, nextID)
				i++ // Skipping the next token as it's merged
			} else {
				newTokens = append(newTokens, tokens[i])
			}
		}

		vocab[nextID] = vocab[bestPair.A] + vocab[bestPair.B]
		merges[bestPair] = nextID
		tokens = newTokens
		nextID++
	}

	return &Tokenizer{
		Vocab:     vocab,
		Merges:    merges,
		VocabSize: nextID,
	}, tokens
}

func (t *Tokenizer) Encode(text string) []int {
	tokens := make([]int, len(text))
	for i, b := range []byte(text) {
		tokens[i] = int(b)
	}

	for {
		bestPair := Pair{-1, -1}
		bestIndex := -1

		for i := 0; i < len(tokens)-1; i++ {
			pair := Pair{tokens[i], tokens[i+1]}
			if _, exists := t.Merges[pair]; exists {
				bestPair = pair
				bestIndex = i
				break
			}
		}

		if bestIndex == -1 {
			break
		}

		newTokens := append(tokens[:bestIndex], t.Merges[bestPair])
		newTokens = append(newTokens, tokens[bestIndex+2:]...)
		tokens = newTokens
	}
	return tokens
}

func (t *Tokenizer) Decode(tokens []int) string {
	var sb strings.Builder
	for _, id := range tokens {
		sb.WriteString(t.Vocab[id])
	}
	return sb.String()
}
