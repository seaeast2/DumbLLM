

def train_model_simple( model, train_loader, val_loader,
                        optimizer, device, num_epochs,
                        eval_freq, eval_iter, start_context, tokenizer):
    # 손실과 지금까지 처리한 토큰 수를 추적하기 위한 리스트를 초기화합니다.
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1
    
    for epoch in range(num_epochs): # 메인 훈련 루프를 시작
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad() # 이전 배치 반복에서 얻은 손실 그레이디언트를 초기화
            loss = calc_loss_batch(
                input_batch, target_batch, model, device
            )
            loss.backward() # 손실 그레이디언트를 계산
            optimizer.step() # 손실 그레이디언트를 사용하여 모델 가중치를 업데이트
            tokens_seen += input_batch.numel()
            globl_step += 1
            
            if global_step % eval_freq == 0: # 추가적인 평가단계
                train_loss, val_loss = evaluate_model(
                    model, train_loader,, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(  f"에포크 {epoch+1} (Step {global_step:06d}): "
                        f"훈련 손실 {train_loss:.3f}, "
                        f"검증 손실 {val_loss: .3f"
                )
        generate_and_print_sample( # 각 에포크 후에 샘플 텍스트를 출력한다.
            model, tokenizer, device, start_context
        )
    return train_losses, val_losses, track_tokens_seen
    
    
    
def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval() # 안정적이고 재현 가능한 결과를 위해 평가하는 동안 드롭아웃을 비활성화
    with torch.no_grad(): # 계산오버헤드를 줄이기 위해 훈련 과정에서 필요하지 않은 그레이디언트 추적을 끕니다.
        train_loss = calc_loss_loader(
            train_loader, model, device, num_batches=eval_iter
        )
        val_loss = calc_loss_loader(
            val_loader, model, device, num_batches=eval_iter
        )
    model.train()
    return train_loss, val_loss
    
def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encode = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, idx=encoded,
            max_new_tokens=50, context_size=context_size
        )
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " ") # 간결한 출력 포멧
    model.train();