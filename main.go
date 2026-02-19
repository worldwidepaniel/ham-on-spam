package main

import (
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"strings"
)

type bagOfWords map[string]int

var (
	hamDirs  = [5]string{"./dataset/enron1/ham/", "./dataset/enron2/ham/", "./dataset/enron3/ham/", "./dataset/enron4/ham/", "./dataset/enron5/ham/"}
	spamDirs = [5]string{"./dataset/enron1/spam/", "./dataset/enron2/spam/", "./dataset/enron3/spam/", "./dataset/enron4/spam/", "./dataset/enron5/spam/"}
)

func tokenize(text string) []string {
	return strings.Fields(text)
}

func addFileToBagOfWords(filePath string, bow bagOfWords) error {
	content, err := os.ReadFile(filePath)
	if err != nil {
		return err
	}
	tokens := tokenize(string(content))
	for _, word := range tokens {
		bow[strings.ToUpper(word)] += 1
	}
	return nil
}

func walkDir(dirPath string, bow bagOfWords) error {
	return filepath.WalkDir(dirPath, func(filePath string, d fs.DirEntry, err error) error {
		if !d.IsDir() {
			err = addFileToBagOfWords(filePath, bow)
			if err != nil {
				return err
			}
		}
		return nil
	})
}

func totalCount(bow bagOfWords) int {
	count := 0
	for word := range bow {
		count += bow[word]
	}
	return count
}

func classifyFile(ham bagOfWords, spam bagOfWords, filePath string) (float64, float64, error) {
	classifiedEmailBow := make(bagOfWords)
	err := addFileToBagOfWords(filePath, classifiedEmailBow)
	if err != nil {
		return 0.0, 0.0, err
	}

	hamTotalCount := totalCount(ham)
	spamTotalCount := totalCount(spam)
	totalCount := hamTotalCount + spamTotalCount

	documentPropability := 0.0
	spamDp := 0.0
	hamDp := 0.0
	hamP := math.Log(float64(hamTotalCount) / float64(totalCount))
	spamP := math.Log(float64(spamTotalCount) / float64(totalCount))
	for token := range classifiedEmailBow {
		if spam[token] != 0 {
			spamDp += math.Log(float64(spam[token]) / float64(spamTotalCount))
		}
		if ham[token] != 0 {
			hamDp += math.Log(float64(ham[token]) / float64(hamTotalCount))
		}
		n := spam[token] + ham[token]
		if n != 0 {
			documentPropability += math.Log(float64(n) / float64(totalCount))
		}
	}
	return hamDp + hamP - documentPropability, spamDp + spamP - documentPropability, nil
}

func clasifyDir(dirPath string, spamBow bagOfWords, hamBow bagOfWords) (int, int, error) {
	spam := 0
	ham := 0
	return spam, ham, filepath.WalkDir(dirPath, func(filePath string, d fs.DirEntry, err error) error {
		if !d.IsDir() {
			hamP, _, err := classifyFile(hamBow, spamBow, filePath)
			if err != nil {
				return err
			}
			if hamP > 60.0 {
				ham += 1
			} else {
				spam += 1
			}
		}
		return nil
	})
}

func main() {
	hamBow := make(bagOfWords)
	spamBow := make(bagOfWords)

	for _, dir := range hamDirs {
		err := walkDir(dir, hamBow)
		if err != nil {
			panic(err)
		}
	}

	for _, dir := range spamDirs {
		err := walkDir(dir, spamBow)
		if err != nil {
			panic(err)
		}
	}

	hamCount, spamCount, err := clasifyDir("./dataset/enron6/ham/", spamBow, hamBow)
	if err != nil {
		panic(err)
	}

	fmt.Printf("Ham propability => %v\n", hamCount)
	fmt.Printf("Spam propability => %v\n", spamCount)
}
