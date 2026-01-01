package main



import (

    "bytes"

    "encoding/json"

    "log"

    "math"

    "math/rand"

    "net/http"

    "sync"

    "sync/atomic" // Added for thread-safe virtual loss

    "time"



    "github.com/notnil/chess"

)



/*

============================

Node Definition

============================

*/



const (

    Cpuct       = 2

    Simulations = 1000

    MaxChildren = 15

    NumWorkers  = 8   // Number of parallel search threads

    VLossAmount = 1.0 // Weight of virtual loss

)



type Node struct {

    Parent   *Node

    Move     *chess.Move

    Prior    float32

    N        int32   // Total visits

    V        int32   // Virtual Loss (in-flight simulations)

    W        float32 // Total value

    Children []*Node

    Expanded bool

    Mutex    sync.Mutex

}



func (n *Node) Q() float32 {

    n.Mutex.Lock()

    defer n.Mutex.Unlock()

    totalVisits := n.N + n.V

    if totalVisits == 0 {

        return 0

    }

    // We treat in-flight simulations as losses (W - V) to encourage exploration

    return (n.W - (float32(n.V) * VLossAmount)) / float32(totalVisits)

}



func (n *Node) U(parentN int32) float32 {

    n.Mutex.Lock()

    defer n.Mutex.Unlock()

    // parentN here should ideally be the sum of visits of parent's children

    return Cpuct * n.Prior * float32(math.Sqrt(float64(parentN))) / float32(1+n.N+n.V)

}



/*

============================

NN Result & Batched Evaluator (Unchanged Structure)

============================

*/



type NNResult struct {

    Value  float32

    Policy map[string]float32

}



type EvalResponse struct {

    Value  float32            `json:"value"`

    Policy map[string]float32 `json:"policy"`

}



type batchRequest struct {

    Game     *chess.Game

    RespChan chan NNResult

}



type BatchedEvaluator struct {

    Client *http.Client

    Batch  chan *batchRequest

    Cache  sync.Map

}



func NewBatchedEvaluator() *BatchedEvaluator {

    e := &BatchedEvaluator{

        Client: &http.Client{Timeout: 10 * time.Second},

        Batch:  make(chan *batchRequest, 1000),

    }

    go e.batchWorker()

    return e

}



func (e *BatchedEvaluator) Evaluate(game *chess.Game) NNResult {

    fen := game.Position().String()

    if v, ok := e.Cache.Load(fen); ok {

        return v.(NNResult)

    }



    respChan := make(chan NNResult, 1)

    req := &batchRequest{Game: game, RespChan: respChan}

    e.Batch <- req

    result := <-respChan

    e.Cache.Store(fen, result)

    return result

}


func (e *BatchedEvaluator) batchWorker() {
    ticker := time.NewTicker(2 * time.Millisecond)
    defer ticker.Stop()
    var pending []*batchRequest

    for {
        select {
        case req := <-e.Batch:
            pending = append(pending, req)
            if len(pending) >= 16 {
                // RUN THIS IN A GOROUTINE so we don't block the collector
                go e.sendBatch(pending) 
                pending = nil
            }
        case <-ticker.C:
            if len(pending) > 0 {
                go e.sendBatch(pending)
                pending = nil
            }
        }
    }
}



func (e *BatchedEvaluator) sendBatch(requests []*batchRequest) {

    fens := make([]string, len(requests))

    for i, r := range requests {

        fens[i] = r.Game.Position().String()

    }



    body, _ := json.Marshal(map[string][]string{"fens": fens})

    resp, err := e.Client.Post("http://localhost:8000/eval-batch", "application/json", bytes.NewBuffer(body))

    if err != nil {

        for _, r := range requests { r.RespChan <- NNResult{} }

        return

    }

    defer resp.Body.Close()



    var results []EvalResponse

    json.NewDecoder(resp.Body).Decode(&results)



    for i, r := range requests {

        // Centering value: model 0..1 -> MCTS -1..1

        centeredValue := (results[i].Value * 2) - 1

        r.RespChan <- NNResult{Value: centeredValue, Policy: results[i].Policy}

    }

}



/*

============================

Engine (Parallelized)

============================

*/



type Evaluator interface {

    Evaluate(game *chess.Game) NNResult

}



type Engine struct {

    Eval     Evaluator

    Rand     *rand.Rand

    lastMove time.Time

}



func NewEngine(eval Evaluator) *Engine {

    return &Engine{

        Eval:     eval,

        Rand:     rand.New(rand.NewSource(time.Now().UnixNano())),

        lastMove: time.Now(),

    }

}



func (e *Engine) BestMove(game *chess.Game) *chess.Move {

    start := time.Now()

    root := &Node{}



    // Initial root expansion

    rootEval := e.Eval.Evaluate(game)

    expand(root, game, rootEval.Policy)



    // --- Parallel Simulation Loop ---

    var wg sync.WaitGroup

    simsPerWorker := Simulations / NumWorkers



    for w := 0; w < NumWorkers; w++ {

        wg.Add(1)

        go func() {

            defer wg.Done()

            for i := 0; i < simsPerWorker; i++ {

                e.simulate(game.Clone(), root)

            }

        }()

    }

    wg.Wait()



    var best *Node

    bestN := int32(-1)

    for _, c := range root.Children {

        if c.N > bestN {

            bestN = c.N

            best = c

        }

    }

    if best == nil {

        best = &Node{Move: game.ValidMoves()[0]}

    }



    move := best.Move

    log.Printf("[ENGINE] Move chosen: %s (Sims: %d, Time: %.3fs)\n",

        move, root.N, time.Since(start).Seconds())

   

    e.lastMove = time.Now()

    return move

}



/*

============================

Simulation / MCTS with Virtual Loss

============================

*/



func (e *Engine) simulate(game *chess.Game, node *Node) float32 {

    path := []*Node{node}



    // 1. Selection with Virtual Loss

    for {

        node.Mutex.Lock()

        if !node.Expanded || len(node.Children) == 0 {

            node.Mutex.Unlock()

            break

        }

       

        // Apply Virtual Loss to discourage other threads from following this exact path

        atomic.AddInt32(&node.V, 1)

       

        best := selectPUCT(node)

        node.Mutex.Unlock()



        game.Move(best.Move)

        node = best

        path = append(path, node)

    }



    // 2. Expansion / Terminal

    var value float32

    if game.Outcome() != chess.NoOutcome {

        switch game.Outcome() {

        case chess.WhiteWon: value = 1

        case chess.BlackWon: value = -1

        default: value = 0

        }

    } else {

        result := e.Eval.Evaluate(game)

        expand(node, game, result.Policy)

        value = result.Value

    }



    // 3. Backup with Virtual Loss Removal

    backup(path, value)

    return value

}



/*

============================

MCTS Helpers

============================

*/



func selectPUCT(n *Node) *Node {

    var best *Node

    bestScore := float32(-1e9)

   

    // parentN for U calculation

    pVisits := n.N + n.V



    for _, c := range n.Children {

        score := c.Q() + c.U(pVisits)

        if score > bestScore {

            bestScore = score

            best = c

        }

    }

    return best

}



func expand(node *Node, game *chess.Game, policy map[string]float32) {

    node.Mutex.Lock()

    defer node.Mutex.Unlock()



    if node.Expanded {

        return

    }



    moves := game.ValidMoves()

    for _, m := range moves {

        uci := m.String()

        prior := policy[uci]

        // If we only have a few children allowed, we rely on the policy to pick the best ones

        if prior <= 0 && len(moves) > 1 {

            continue

        }



        node.Children = append(node.Children, &Node{

            Parent: node,

            Move:   m,

            Prior:  prior,

        })

    }

    node.Expanded = true

}



func backup(path []*Node, value float32) {

    // Backpropagate from leaf to root

    for i := len(path) - 1; i >= 0; i-- {

        n := path[i]

        n.Mutex.Lock()

       

        // Remove Virtual Loss (except for the leaf node which didn't have one added)

        if i < len(path)-1 {

            atomic.AddInt32(&n.V, -1)

        }

       

        n.N++

        n.W += value

        n.Mutex.Unlock()

       

        // Flip value for the next parent (White perspective vs Black perspective)

        value = -value

    }

}